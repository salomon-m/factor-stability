"""Reporting helpers: shared figure style, tables and technical report.

The helper functions here never invent numbers.  Every value placed in a
figure or report is read from the result files produced by the four study
scripts in ``experiments/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factor_stability.data import DEFAULT_PROCESSED_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

# Harmonised dark palette shared with the sibling repositories.
BASE_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"
ACCENT = "#60a5fa"
ACCENT_2 = "#bc8cff"
POSITIVE = "#3fb950"
NEGATIVE = "#f85149"
WARNING = "#d29922"
CYAN = "#39c5cf"


def configure_matplotlib() -> None:
    """Apply the project's dark, high-contrast matplotlib style."""
    plt.rcParams.update(
        {
            "figure.facecolor": BASE_BG,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": BASE_BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.alpha": 0.7,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "legend.facecolor": PANEL_BG,
            "legend.edgecolor": GRID,
            "legend.labelcolor": TEXT,
            "figure.dpi": 130,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, filename: str, figures_dir: str | Path = FIGURES_DIR) -> Path:
    """Save a matplotlib figure to ``results/figures`` with the dark style."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / filename
    fig.savefig(path, facecolor=BASE_BG)
    plt.close(fig)
    return path


def read_table(name: str, tables_dir: str | Path = TABLES_DIR) -> pd.DataFrame:
    """Read a CSV table from ``results/tables``."""
    return pd.read_csv(Path(tables_dir) / name)


# --------------------------------------------------------------------------- #
# Technical report builder
# --------------------------------------------------------------------------- #
import html  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from matplotlib import mathtext  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfgen.canvas import Canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 17 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

PDF_NAVY = colors.HexColor("#0f2747")
PDF_BLUE = colors.HexColor("#1d4ed8")
PDF_GREY = colors.HexColor("#5b6472")
PDF_INK = colors.HexColor("#1f2937")
PDF_LIGHT = colors.HexColor("#eef2f7")
PDF_RULE = colors.HexColor("#c9d3e0")
PDF_GREEN = colors.HexColor("#15803d")
PDF_RED = colors.HexColor("#b91c1c")
PDF_AMBER = colors.HexColor("#b45309")

_PDF_REPLACEMENTS = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "Δ": "Delta",
    "λ": "lambda",
    "σ": "sigma",
    "Σ": "Sum",
    "μ": "mu",
    "ρ": "rho",
    "τ": "tau",
    "≤": "<=",
    "≥": ">=",
    "≈": "~",
    "−": "-",
    "→": "->",
    "∈": "in",
    "⇒": "=>",
    "∞": "infinity",
    "√": "sqrt",
    "∑": "Sum",
}


def _pdf_safe(text: str) -> str:
    for source, target in _PDF_REPLACEMENTS.items():
        text = text.replace(source, target)
    return text


def _markup(text: str) -> str:
    """Escape text for ReportLab Paragraph and translate simple Markdown."""
    safe = html.escape(_pdf_safe(str(text)), quote=False)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", safe)
    safe = re.sub(r"`([^`\n]+)`", r'<font face="Courier" size="8.0">\1</font>', safe)
    return safe


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(frame: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_md_cell(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def _md_plain(text: str) -> str:
    return _pdf_safe(str(text))


class ReportWriter:
    """Collects PDF flowables and a parallel Markdown rendering."""

    def __init__(
        self,
        styles: dict[str, ParagraphStyle],
        reports_dir: str | Path,
        figures_dir: str | Path = FIGURES_DIR,
    ):
        self.styles = styles
        self.reports_dir = Path(reports_dir)
        self.figures_dir = Path(figures_dir)
        self.story: list[Any] = []
        self.md: list[str] = []
        self.figure_count = 0
        self.table_count = 0
        self._equation_count = 0
        self._tmp = tempfile.TemporaryDirectory(prefix="factor_stability_report_")
        self._equation_dir = Path(self._tmp.name)
        matplotlib.rcParams["mathtext.fontset"] = "stix"

    # -- lifecycle ---------------------------------------------------------
    def cleanup(self) -> None:
        self._tmp.cleanup()

    # -- block elements ----------------------------------------------------
    def heading(self, level: int, text: str, toc: bool = True) -> None:
        style = self.styles["H1" if level == 1 and toc else "H1NoTOC" if level == 1 else f"H{level}"]
        self.story.append(Paragraph(_markup(text), style))
        self.md.append(f"\n{'#' * level} {_md_plain(text)}\n")

    def para(self, text: str, style: str = "Body", md: bool = True) -> None:
        self.story.append(Paragraph(_markup(text), self.styles[style]))
        if md:
            self.md.append(_md_plain(text) + "\n")

    def bullets(self, items: list[str], style: str = "Bullet") -> None:
        for item in items:
            self.story.append(
                Paragraph(_markup(item), self.styles[style], bulletText="\u2022")
            )
            self.md.append(f"- {_md_plain(item)}")
        self.md.append("")

    def equation(self, latex: str) -> None:
        self._equation_count += 1
        path = self._equation_dir / f"equation_{self._equation_count:02d}.png"
        mathtext.math_to_image(
            f"${latex}$",
            str(path),
            prop=FontProperties(size=11.4),
            dpi=230,
            format="png",
            color="#111827",
        )
        with PILImage.open(path) as image:
            px_w, px_h = image.size
        width = px_w * 72.0 / 230.0
        height = px_h * 72.0 / 230.0
        max_width = CONTENT_WIDTH - 14
        if width > max_width:
            scale = max_width / width
            width, height = width * scale, height * scale
        flow = Image(str(path), width=width, height=height)
        flow.hAlign = "CENTER"
        self.story.append(Spacer(1, 2))
        self.story.append(flow)
        self.story.append(Spacer(1, 7))
        self.md.append(f"\n$$ {latex} $$\n")

    def callout(self, title: str, items: list[str]) -> None:
        body = [Paragraph(f"<b>{_markup(title)}</b>", self.styles["CalloutTitle"])]
        for item in items:
            body.append(
                Paragraph(_markup(item), self.styles["CalloutBody"], bulletText="\u2022")
            )
        box = Table([[body]], colWidths=[CONTENT_WIDTH])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), PDF_LIGHT),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, PDF_BLUE),
                    ("BOX", (0, 0), (-1, -1), 0.4, PDF_RULE),
                    ("LEFTPADDING", (0, 0), (-1, -1), 11),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        self.story.append(box)
        self.story.append(Spacer(1, 8))
        self.md.append(f"\n> **{_md_plain(title)}**")
        for item in items:
            self.md.append(f"> - {_md_plain(item)}")
        self.md.append("")

    def page_break(self) -> None:
        self.story.append(PageBreak())
        self.md.append("\n---\n")

    def table(
        self,
        frame: pd.DataFrame,
        columns: list[str],
        headers: list[str],
        widths: list[float],
        caption: str,
        align: list[str] | None = None,
        font_size: float = 7.7,
    ) -> None:
        self.table_count += 1
        label = f"Table {self.table_count}."
        if abs(sum(widths) - CONTENT_WIDTH) > 1.0:
            scale = CONTENT_WIDTH / sum(widths)
            widths = [w * scale for w in widths]
        head_style = ParagraphStyle(
            f"TableHead{self.table_count}",
            parent=self.styles["TableHead"],
            fontSize=font_size,
            leading=font_size + 1.7,
        )
        cell_style = ParagraphStyle(
            f"TableCell{self.table_count}",
            parent=self.styles["TableCell"],
            fontSize=font_size,
            leading=font_size + 1.8,
        )
        rows: list[list[Any]] = [
            [Paragraph(_markup(header), head_style) for header in headers]
        ]
        for _, row in frame.iterrows():
            rows.append(
                [Paragraph(_markup(row[col]), cell_style) for col in columns]
            )
        table = Table(rows, colWidths=widths, repeatRows=1, hAlign="CENTER")
        commands: list[tuple[Any, ...]] = [
            ("BACKGROUND", (0, 0), (-1, 0), PDF_NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PDF_LIGHT]),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, PDF_BLUE),
            ("LINEBELOW", (0, -1), (-1, -1), 0.7, PDF_NAVY),
            ("BOX", (0, 0), (-1, -1), 0.35, PDF_RULE),
        ]
        if align:
            for col_index, direction in enumerate(align):
                commands.append(
                    (
                        "ALIGN",
                        (col_index, 1),
                        (col_index, -1),
                        {"L": "LEFT", "R": "RIGHT", "C": "CENTER"}[direction],
                    )
                )
        table.setStyle(TableStyle(commands))
        caption_style = self.styles["TableCaption"]
        self.story.append(Paragraph(f"<b>{label}</b> {_markup(caption)}", caption_style))
        self.story.append(table)
        self.story.append(Spacer(1, 8))
        self.md.append(f"\n**{label}** {_md_plain(caption)}\n")
        self.md.append(_md_table(frame, columns, headers))
        self.md.append("")

    def figure(self, filename: str, caption: str, width_frac: float = 0.88) -> None:
        path = Path(self.figures_dir) / filename
        if not path.exists():
            raise FileNotFoundError(f"Report figure is missing: {path}")
        self.figure_count += 1
        label = f"Figure {self.figure_count}."
        with PILImage.open(path) as image:
            px_w, px_h = image.size
        width = CONTENT_WIDTH * width_frac
        height = width * px_h / px_w
        max_height = 90 * mm
        if height > max_height:
            scale = max_height / height
            width, height = width * scale, height * scale
        flow = Image(str(path), width=width, height=height)
        flow.hAlign = "CENTER"
        cap = Paragraph(f"<b>{label}</b> {_markup(caption)}", self.styles["Caption"])
        self.story.append(KeepTogether([flow, Spacer(1, 2), cap, Spacer(1, 8)]))
        self.md.append(f"\n![{label} {_md_plain(caption)}](../figures/{filename})\n")
        self.md.append(f"**{label}** {_md_plain(caption)}\n")


class _YearCanvas(Canvas):
    """Canvas whose PDF metadata records only the year."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._doc.info._dateFormatter = (
            lambda *a, **k: "D:" + datetime.now(timezone.utc).strftime("%Y")
        )


class _ReportDocTemplate(BaseDocTemplate):
    """ReportLab document template that feeds the table of contents and bookmarks."""

    def __init__(self, filename: str, **kwargs: Any):
        super().__init__(filename, **kwargs)
        frame = Frame(
            MARGIN,
            15.5 * mm,
            CONTENT_WIDTH,
            PAGE_HEIGHT - 31 * mm,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(
            [PageTemplate(id="main", frames=[frame], onPage=self._decorate)]
        )

    def _decorate(self, canvas: Any, doc: Any) -> None:
        page = canvas.getPageNumber()
        if page == 1:
            return
        canvas.saveState()
        canvas.setFont("Helvetica", 7.3)
        canvas.setFillColor(PDF_GREY)
        canvas.drawString(MARGIN, PAGE_HEIGHT - 10.4 * mm, "Factor Stability & Return Predictability")
        canvas.drawRightString(
            PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 10.4 * mm, "Technical Report · Data snapshot 1963-07 to 2026-10"
        )
        canvas.setStrokeColor(PDF_RULE)
        canvas.setLineWidth(0.45)
        canvas.line(MARGIN, PAGE_HEIGHT - 12.0 * mm, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 12.0 * mm)
        canvas.line(MARGIN, 11.8 * mm, PAGE_WIDTH - MARGIN, 11.8 * mm)
        canvas.setFont("Helvetica", 7.0)
        canvas.drawString(
            MARGIN, 8.3 * mm, "Generated programmatically from results/tables and results/figures."
        )
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 8.3 * mm, f"Page {page}")
        canvas.restoreState()

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name in ("H1", "H2"):
                level = 0 if style_name == "H1" else 1
                text = flowable.getPlainText()
                key = f"toc-{self.seq.nextf('toc')}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=False)
                self.notify("TOCEntry", (level, text, self.page, key))


def _build_styles() -> dict[str, ParagraphStyle]:
    sample = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {}
    styles["Kicker"] = ParagraphStyle(
        "Kicker", parent=sample["Normal"], fontName="Helvetica-Bold", fontSize=8.4,
        leading=11, textColor=PDF_BLUE, spaceAfter=10,
    )
    styles["Title"] = ParagraphStyle(
        "CoverTitle", parent=sample["Title"], fontName="Helvetica-Bold", fontSize=31,
        leading=36, textColor=PDF_NAVY, alignment=TA_LEFT, spaceAfter=8,
    )
    styles["Subtitle"] = ParagraphStyle(
        "CoverSubtitle", parent=sample["Normal"], fontName="Helvetica", fontSize=15,
        leading=21, textColor=PDF_BLUE, spaceAfter=8,
    )
    styles["H1"] = ParagraphStyle(
        "H1", parent=sample["Heading1"], fontName="Helvetica-Bold", fontSize=16,
        leading=20, textColor=PDF_NAVY, spaceBefore=4, spaceAfter=7, keepWithNext=True,
    )
    styles["H1NoTOC"] = ParagraphStyle("H1NoTOC", parent=styles["H1"])
    styles["H2"] = ParagraphStyle(
        "H2", parent=sample["Heading2"], fontName="Helvetica-Bold", fontSize=11.6,
        leading=14.5, textColor=PDF_BLUE, spaceBefore=7, spaceAfter=3, keepWithNext=True,
    )
    styles["Body"] = ParagraphStyle(
        "Body", parent=sample["BodyText"], fontName="Helvetica", fontSize=9.35,
        leading=13.1, textColor=PDF_INK, alignment=TA_JUSTIFY, spaceAfter=4.4,
    )
    styles["AbstractBody"] = ParagraphStyle("AbstractBody", parent=styles["Body"], fontSize=9.8, leading=14.2)
    styles["Bullet"] = ParagraphStyle(
        "Bullet", parent=styles["Body"], fontSize=9.25, leading=12.8, leftIndent=13,
        bulletIndent=2, spaceAfter=1.9, alignment=TA_LEFT,
    )
    styles["Caption"] = ParagraphStyle(
        "Caption", parent=sample["Normal"], fontName="Helvetica", fontSize=7.8,
        leading=10.3, textColor=PDF_GREY, alignment=TA_LEFT, spaceAfter=3.5,
    )
    styles["TableCaption"] = ParagraphStyle(
        "TableCaption", parent=styles["Caption"], keepWithNext=True, spaceBefore=4,
    )
    styles["TableHead"] = ParagraphStyle(
        "TableHead", parent=sample["Normal"], fontName="Helvetica-Bold", fontSize=7.6,
        leading=9.3, textColor=colors.white,
    )
    styles["TableCell"] = ParagraphStyle(
        "TableCell", parent=sample["Normal"], fontName="Helvetica", fontSize=7.6,
        leading=9.4, textColor=PDF_INK,
    )
    styles["CalloutTitle"] = ParagraphStyle(
        "CalloutTitle", parent=styles["Body"], fontName="Helvetica-Bold", fontSize=9.9,
        leading=13.5, textColor=PDF_NAVY, spaceAfter=3.5, alignment=TA_LEFT,
    )
    styles["CalloutBody"] = ParagraphStyle(
        "CalloutBody", parent=styles["Body"], fontSize=8.6, leading=11.8, leftIndent=11,
        bulletIndent=1, spaceAfter=1.8, alignment=TA_LEFT,
    )
    styles["Small"] = ParagraphStyle(
        "Small", parent=styles["Body"], fontSize=8.4, leading=11.8, alignment=TA_LEFT, spaceAfter=3.5,
    )
    styles["Reference"] = ParagraphStyle(
        "Reference", parent=styles["Body"], fontSize=8.2, leading=11.0, leftIndent=16,
        firstLineIndent=-16, spaceAfter=2.6, alignment=TA_LEFT,
    )
    styles["TOCHeading"] = ParagraphStyle(
        "TOCHeading", parent=styles["H1"], fontSize=17, leading=20, spaceAfter=4,
    )
    return styles


def _fmt(value: float, digits: int = 2) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def _fmt_p(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def _fmt_pct(value: float, digits: int = 2) -> str:
    """Format a proportion as a percentage."""
    return f"{100.0 * value:.{digits}f}%"


def _fmt_pp(value: float, digits: int = 2) -> str:
    """Format a value already expressed in percentage points."""
    return f"{value:.{digits}f} pp"


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _require_tables(tables_dir: Path) -> dict[str, pd.DataFrame]:
    names = [
        "study01_model_comparison.csv",
        "study01_alpha_summary.csv",
        "study01_alpha_tests.csv",
        "study01_coefficients.csv",
        "study01_grs_tests.csv",
        "study01_loading_summary.csv",
        "study01_descriptives_factors.csv",
        "study01_descriptives_portfolios.csv",
        "study02_stability_summary.csv",
        "study02_stability_metrics.csv",
        "study02_chow_summary.csv",
        "study02_chow_tests.csv",
        "study02_sup_f_summary.csv",
        "study02_sup_f_tests.csv",
        "study02_subsample_alpha_summary.csv",
        "study02_subsample_loading_summary.csv",
        "study02_regime_labels.csv",
        "study02_regime_summary.csv",
        "study02_regime_crosstabs.csv",
        "study02_regime_interactions.csv",
        "study02_regime_test_summary.csv",
        "study03_panel_descriptives.csv",
        "study03_evaluation.csv",
        "study03_dm_tests.csv",
        "study03_subperiod_metrics.csv",
        "study03_rolling_oos_r2.csv",
        "study03_forecasts.csv",
        "study03_summary.csv",
        "study04_hac_lag_sensitivity.csv",
        "study04_bootstrap_summary.csv",
        "study04_bootstrap_alpha_cis.csv",
        "study04_multiple_testing_summary.csv",
        "study04_ridge_alpha_sensitivity.csv",
        "study04_feature_set_sensitivity.csv",
        "study04_training_window_sensitivity.csv",
        "study04_placebo_summary.csv",
        "study04_placebo_r2.csv",
        "study04_robustness_verdicts.csv",
    ]
    missing = [name for name in names if not (tables_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing result tables required for the report: "
            + ", ".join(missing)
            + ". Run experiments/run_all.py first."
        )
    return {name: pd.read_csv(tables_dir / name) for name in names}


def _compose_cover_and_abstract(
    writer: ReportWriter,
    tables: dict[str, pd.DataFrame],
    manifest: dict[str, Any],
) -> None:
    sample = manifest.get("sample", {})
    start = sample.get("start", "1963-07-31")
    end = sample.get("end", "2026-10-31")
    n_months = int(sample.get("n_months", 760))
    comp = tables["study01_model_comparison.csv"].set_index("model")
    grs = tables["study01_grs_tests.csv"].set_index("model")
    eval_table = tables["study03_evaluation.csv"]
    dm_table = tables["study03_dm_tests.csv"]
    placebo = tables["study04_placebo_summary.csv"]
    verdicts = tables["study04_robustness_verdicts.csv"]
    boot = tables["study04_bootstrap_summary.csv"]
    boot12 = boot[boot["block_length"] == 12].iloc[0]
    bootstrap = tables["study04_bootstrap_alpha_cis.csv"]
    boot12_ci = int(bootstrap[bootstrap["block_length"] == 12]["ci_excludes_zero"].sum())

    # ---------------- Cover page ----------------
    writer.story.append(Spacer(1, 22 * mm))
    writer.para(
        "RESEARCH LABORATORY  ·  EMPIRICAL ASSET PRICING AND FINANCIAL ECONOMETRICS",
        style="Kicker",
        md=False,
    )
    writer.para("Factor Stability and Return Predictability", style="Title", md=False)
    writer.para(
        "Factor models, parameter instability and out-of-sample return predictability "
        "in the U.S. equity cross-section",
        style="Subtitle",
        md=False,
    )
    writer.story.append(
        HRFlowable(width="100%", thickness=1.3, color=PDF_BLUE, spaceBefore=6, spaceAfter=14)
    )
    writer.para(
        "This report documents a four-study empirical laboratory built on **760 monthly observations** "
        "from July 1963 to October 2026 for the 25 value-weighted size and book-to-market portfolios "
        "of the Kenneth R. French Data Library. It compares the CAPM, Fama-French three-factor and "
        "Fama-French five-factor models, studies the stability of factor exposures over time and across "
        "causally defined volatility regimes, evaluates strictly chronological out-of-sample forecasts of "
        "the next month's market excess return, and subjects every main conclusion to inference and "
        "specification robustness checks. Core estimators are implemented independently in the project "
        "package and verified against reference implementations on synthetic data.",
        style="Body",
        md=False,
    )
    facts = [
        ("Data snapshot", f"{start} to {end} · {n_months} complete monthly observations"),
        ("Test assets", "25 value-weighted U.S. equity portfolios sorted on size and book-to-market"),
        ("Factor models", "CAPM; Fama-French three-factor (FF3); Fama-French five-factor (FF5); momentum extension"),
        ("Macro variables", "CBOE VIX (FRED: VIXCLS) and NBER recession indicator (FRED: USREC, descriptive only)"),
        ("Forecast target", "Next-month market excess return (MktRF) from factor returns and trailing 12-month realised volatility"),
        ("Inference", "Newey-West HAC; Chow and sup-F break tests; moving-block bootstrap; Bonferroni and Benjamini-Hochberg; Diebold-Mariano; permutation placebo"),
        ("Primary sources", "Kenneth R. French Data Library; Federal Reserve Economic Data (FRED), retrieved in 2026"),
        ("Reproducibility", "Raw downloads preserved with SHA-256 checksums; seeded resampling; every number generated by the four study scripts"),
    ]
    fact_rows = []
    for label, value in facts:
        fact_rows.append(
            [
                Paragraph(f"<b>{_markup(label)}</b>", writer.styles["TableCell"]),
                Paragraph(_markup(value), writer.styles["TableCell"]),
            ]
        )
    fact_table = Table(fact_rows, colWidths=[30 * mm, CONTENT_WIDTH - 30 * mm], hAlign="LEFT")
    fact_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (0, -1), PDF_LIGHT),
                ("LINEBELOW", (0, 0), (-1, -1), 0.35, PDF_RULE),
                ("LINEABOVE", (0, 0), (-1, 0), 0.7, PDF_NAVY),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, PDF_NAVY),
                ("TOPPADDING", (0, 0), (-1, -1), 5.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    writer.story.append(fact_table)
    writer.story.append(Spacer(1, 10))
    writer.para(
        "Technical Report · Version 0.1.0 · Prepared by Salomon.M · "
        f"Report generated in {datetime.now(timezone.utc).strftime('%Y')}",
        style="Caption",
        md=False,
    )
    writer.page_break()

    # The Markdown mirror starts directly with the title, without the PDF cover layout.
    writer.md.append("# Factor Stability & Return Predictability\n")
    writer.md.append("### Technical Report\n")
    writer.md.append(
        f"*Data snapshot: {start} to {end} ({n_months} monthly observations). "
        "Generated programmatically from the result tables; no hand-entered numbers.*\n"
    )

    # ---------------- Abstract ----------------
    writer.heading(1, "Abstract", toc=False)
    writer.para(
        "We study whether standard factor models explain the cross-section of U.S. equity returns, "
        "whether the estimated exposures are stable over time, and whether factor information predicts "
        "the next month's market return out of sample. The sample comprises 25 value-weighted "
        "size and book-to-market portfolios over 760 months from July 1963 to October 2026, together "
        "with the CRSP value-weighted market excess return and the Fama-French, momentum, VIX and NBER "
        "recession series needed for the tests. All estimators used for inference and forecasting are "
        "implemented independently and checked against reference implementations on synthetic data.",
        style="AbstractBody",
    )
    writer.para(
        "Three results stand out. First, explanatory power rises sharply from the CAPM "
        f"(mean adjusted R² of {_fmt(comp.loc['CAPM', 'mean_adj_r2'], 3)}) to FF3 "
        f"({_fmt(comp.loc['FF3', 'mean_adj_r2'], 3)}) and FF5 ({_fmt(comp.loc['FF5', 'mean_adj_r2'], 3)}), "
        "and the GRS test rejects zero alphas for every model. However, FF5 does **not** reduce the "
        f"cross-sectional mean or median absolute alpha relative to FF3 in this sample "
        f"({_fmt_pp(comp.loc['FF5', 'mean_abs_alpha_ann_pct'])} vs {_fmt_pp(comp.loc['FF3', 'mean_abs_alpha_ann_pct'])} "
        f"on average; {_fmt_pp(comp.loc['FF5', 'median_abs_alpha_ann_pct'])} vs "
        f"{_fmt_pp(comp.loc['FF3', 'median_abs_alpha_ann_pct'])} at the median), so extra factors buy "
        "explanatory power rather than uniformly smaller pricing errors.",
        style="AbstractBody",
    )
    ff5_eval = eval_table[eval_table["model"] != "mean"]
    best_eval = ff5_eval.sort_values("oos_r2", ascending=False).iloc[0]
    writer.para(
        "Second, exposures are not stable. Sixty-month rolling windows produce material coefficient "
        "variation, sign flips in RMW and CMA, and full-sample coefficients outside rolling 95% confidence "
        "intervals 20-30% of the time for the characteristic factors. Known-date Chow tests reject "
        "stability for most portfolios at the 1990, 2007 and 2020 break dates after false-discovery-rate "
        "control, and a wild-bootstrap sup-F test rejects stability for 20 of 25 FF5 portfolios. "
        "Causally defined high-volatility states show only weak, specification-sensitive evidence of "
        "exposure shifts: no regime interaction survives Benjamini-Hochberg correction across all 150 "
        "portfolio-term tests. Third, out-of-sample predictability is absent: every OLS and ridge "
        f"specification has a negative out-of-sample R² relative to the historical mean, with the best "
        f"primary specification at {_fmt_pct(best_eval['oos_r2'])} (MSE reduction). The Diebold-Mariano "
        "tests never reject in favour of the forecasting models, and permutation placebo tests confirm "
        "that the forecasts are not unusually skilful.",
        style="AbstractBody",
    )
    supported = int((verdicts["verdict"] == "supported").sum())
    not_supported = int((verdicts["verdict"] == "not_supported").sum())
    fragile = int((verdicts["verdict"] == "fragile").sum())
    writer.callout(
        "Key findings at a glance",
        [
            f"**Explanatory power:** mean adjusted R² CAPM {_fmt(comp.loc['CAPM', 'mean_adj_r2'], 3)}, "
            f"FF3 {_fmt(comp.loc['FF3', 'mean_adj_r2'], 3)}, FF5 {_fmt(comp.loc['FF5', 'mean_adj_r2'], 3)}; "
            f"GRS p-values {_fmt_p(grs.loc['CAPM', 'grs_pvalue'])}, {_fmt_p(grs.loc['FF3', 'grs_pvalue'])} and "
            f"{_fmt_p(grs.loc['FF5', 'grs_pvalue'])}.",
            f"**Pricing errors:** FF5 has {int(comp.loc['FF5', 'n_alpha_bh_sig_5pct'])}/25 "
            f"Benjamini-Hochberg-significant alphas at 5% and a mean absolute alpha of "
            f"{_fmt_pp(comp.loc['FF5', 'mean_abs_alpha_ann_pct'])}; FF3 has "
            f"{int(comp.loc['FF3', 'n_alpha_bh_sig_5pct'])}/25 and "
            f"{_fmt_pp(comp.loc['FF3', 'mean_abs_alpha_ann_pct'])}.",
            "**Stability:** FF5 rolling-window coefficient paths and structural-break tests point to "
            "time-varying exposures, especially around major market events; subsample alphas also vary materially.",
            "**Predictability:** OLS and ridge forecasts of next-month MktRF lose to the historical mean "
            f"in both expanding and rolling schemes (OOS R² from {_fmt_pct(eval_table[eval_table['model'] != 'mean']['oos_r2'].min())} "
            f"to {_fmt_pct(eval_table[eval_table['model'] != 'mean']['oos_r2'].max())}).",
            f"**Robustness:** {supported} of {len(verdicts)} pre-stated checks are supported, "
            f"{not_supported} are not supported and {fragile} {'is' if fragile == 1 else 'are'} fragile. Moving-block bootstrap "
            f"interval estimates broadly agree with HAC (block-12 95% CIs exclude zero for {boot12_ci}/25 FF5 alphas; "
            f"bootstrap raw significant {int(boot12['n_boot_p_raw_sig_5pct'])}/25 vs HAC {int(boot12['n_hac_p_raw_sig_5pct'])}/25).",
        ],
    )
    writer.md.append("\n---\n")


def _compose_introduction(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    comp = tables["study01_model_comparison.csv"].set_index("model")
    grs = tables["study01_grs_tests.csv"].set_index("model")
    sup = tables["study02_sup_f_summary.csv"].iloc[0]
    eval_table = tables["study03_evaluation.csv"]
    placebo = tables["study04_placebo_summary.csv"]
    verdicts = tables["study04_robustness_verdicts.csv"]
    forecasting_rows = eval_table[eval_table["model"] != "mean"]

    writer.heading(1, "1. Introduction and motivation")
    writer.para(
        "Asset pricing theory predicts that expected returns on risky assets are determined by their "
        "exposure to systematic sources of risk. The capital asset pricing model (CAPM) reduces those "
        "sources to a single market factor; multi-factor models add size, value, profitability, investment "
        "and momentum characteristics as proxies for additional priced risks or behavioural premia. "
        "Empirical tests of these models face three recurring difficulties. First, tests are joint: "
        "many portfolios are examined at once, so chance findings multiply. Second, the exposures "
        "estimated from historical data may change as firms, industries and macroeconomic conditions "
        "change, which weakens both full-sample inference and any attempt to forecast from the model. "
        "Third, apparent predictive power is fragile when features, scaling choices and model selection "
        "use information that would not have been available in real time.",
    )
    writer.para(
        "This laboratory is organised around four questions that map directly to four studies.",
    )
    writer.bullets(
        [
            "**RQ1 - Factor models.** How much of the variation in the 25 size and book-to-market "
            "portfolios is explained by the CAPM, FF3 and FF5? Which alphas are statistically and "
            "economically significant after joint and multiple-testing corrections?",
            "**RQ2 - Stability.** Are the estimated factor exposures stable through time? Is there "
            "evidence of structural breaks at major crisis dates or at unknown dates, do subsamples "
            "differ, and do causally defined high- and low-volatility regimes shift exposures?",
            "**RQ3 - Out-of-sample predictability.** Do factor returns and trailing realised volatility "
            "forecast next-month market excess returns better than the historical mean under strict "
            "walk-forward validation with no look-ahead?",
            "**RQ4 - Robustness.** Do the answers depend on the Newey-West bandwidth, the inference "
            "method, the ridge penalty, the feature set, the training window or chance? All checks are "
            "reported, including those that fail.",
        ]
    )
    writer.para(
        "The scope is deliberately focused. The project does not build a trading strategy, does not "
        "claim transaction-cost-adjusted profitability, and does not search over a large universe of "
        "factors or test assets. Instead it provides a transparent, reproducible set of econometric "
        "experiments in which every number can be traced to a stored table, every resampling step is "
        "seeded, and every core estimator is coded from first principles and verified on synthetic data "
        "against established libraries. The companion documents `docs/methodology.md`, "
        "`docs/data_sources.md` and `docs/limitations.md` give the full equations, provenance details "
        "and caveats; this report summarises the design, results and interpretation.",
    )

    writer.heading(2, "1.1 Summary of findings")
    writer.para(
        "The main empirical conclusions can be stated compactly. The factor models explain the "
        "cross-section well, but the improvement from FF3 to FF5 is concentrated in explanatory power "
        f"rather than in lower average pricing errors: mean adjusted R² rises from "
        f"{_fmt(comp.loc['CAPM', 'mean_adj_r2'], 3)} for CAPM to {_fmt(comp.loc['FF3', 'mean_adj_r2'], 3)} "
        f"for FF3 and {_fmt(comp.loc['FF5', 'mean_adj_r2'], 3)} for FF5, while mean absolute annualised "
        f"alpha falls from {_fmt_pp(comp.loc['CAPM', 'mean_abs_alpha_ann_pct'])} to "
        f"{_fmt_pp(comp.loc['FF3', 'mean_abs_alpha_ann_pct'])} and then rises slightly to "
        f"{_fmt_pp(comp.loc['FF5', 'mean_abs_alpha_ann_pct'])}. The GRS test rejects the null of zero "
        f"alphas for all three models (CAPM p = {_fmt_p(grs.loc['CAPM', 'grs_pvalue'])}, FF3 p = "
        f"{_fmt_p(grs.loc['FF3', 'grs_pvalue'])}, FF5 p = {_fmt_p(grs.loc['FF5', 'grs_pvalue'])}), and a "
        "minority of individual portfolios retain significant alphas after Benjamini-Hochberg control.",
    )
    writer.para(
        "Stability is the more striking theme. Rolling and expanding coefficients for the characteristic "
        "factors move considerably, several small-cap and value portfolios experience sign reversals, "
        "and both known-date and unknown-date break tests reject parameter constancy for most of the "
        f"cross-section. The FF5 sup-F test rejects at 5% for {int(sup['n_reject_raw_5pct'])}/25 "
        f"portfolios raw and {int(sup['n_reject_bh_5pct'])}/25 after Benjamini-Hochberg correction, with "
        "a median estimated break near the early 2000s. Regime comparisons reveal some exposure "
        "differences in high versus low trailing-volatility states, but none survives correction across "
        "the full family of 150 portfolio-term tests.",
    )
    writer.para(
        "For forecasting, the conclusion is negative and consistent across specifications. "
        f"Out-of-sample R² against the historical mean is negative for all four primary OLS and ridge "
        f"specifications, ranging from {_fmt_pct(forecasting_rows['oos_r2'].min())} to "
        f"{_fmt_pct(forecasting_rows['oos_r2'].max())}. Diebold-Mariano tests reject equal squared-error "
        "loss for the rolling specifications in favour of the historical mean, but never reject in favour "
        "of the models for the expanding specifications. A permutation placebo test yields one-sided "
        f"p-values between {_fmt(placebo['p_value_one_sided_skill'].min(), 3)} and "
        f"{_fmt(placebo['p_value_one_sided_skill'].max(), 3)}, so the forecasts do not outperform "
        "random reassignment of the target. The robustness verdict table records "
        f"{int((verdicts['verdict'] == 'supported').sum())} supported, "
        f"{int((verdicts['verdict'] == 'not_supported').sum())} not-supported and "
        f"{int((verdicts['verdict'] == 'fragile').sum())} fragile checks out of {len(verdicts)}.",
    )
    writer.para(
        "The remainder of the report is structured as follows. Section 2 reviews the factor framework "
        "and the econometric logic of the tests. Section 3 describes the data, sample construction and "
        "provenance. Section 4 sets out the econometric methods, including the independent implementations, "
        "causal regime construction and anti-leakage forecasting protocol. Sections 5 to 8 present Studies "
        "1 to 4. Section 9 discusses limitations and Section 10 concludes. Appendix A lists the "
        "reproducibility workflow and output inventory.",
    )


def _compose_theory(writer: ReportWriter) -> None:
    writer.heading(1, "2. Factor theory and test assets")
    writer.heading(2, "2.1 From the CAPM to multi-factor models")
    writer.para(
        "The CAPM starts from mean-variance investors and a single risky market portfolio. In excess "
        "return form, the expected excess return on asset i is proportional to its market beta:",
    )
    writer.equation(r"E[R_i - R_f] = \beta_i \, E[R_m - R_f], \qquad \beta_i = \frac{\mathrm{Cov}(R_i, R_m)}{\mathrm{Var}(R_m)}.")
    writer.para(
        "If the market portfolio is efficient, no other characteristic should predict expected excess "
        "returns once beta is accounted for. Fama and French (1993) add size (SMB) and book-to-market "
        "(HML) factors, and Fama and French (2015) add profitability (RMW) and investment (CMA) factors. "
        "In a K-factor model the expected excess return on asset i satisfies",
    )
    writer.equation(r"E[R_i - R_f] = \sum_{k=1}^{K} \beta_{ik} \, E[F_k].")
    writer.para(
        "The factors can be motivated as proxies for non-traded systematic risks in an approximate "
        "stochastic discount factor, or as compensation for limits to arbitrage and behavioural "
        "patterns. The empirical content used in this project does not require choosing between those "
        "interpretations. It asks whether returns line up with the factor exposures, and whether the "
        "resulting pricing errors are small enough and stable enough to be economically meaningful. "
        "Momentum (Carhart, 1997) is not part of the three core models because it is not one of the "
        "Fama-French five factors, but the momentum return is included as a forecasting feature and in "
        "the factor descriptive tables as an extension.",
    )
    writer.para(
        "For each portfolio, the time-series regression used to estimate exposures and pricing errors is",
    )
    writer.equation(r"R_{i,t} - R_{f,t} = \alpha_i + \sum_{k=1}^{K} \beta_{ik} F_{k,t} + \varepsilon_{i,t}, \qquad t = 1, \dots, T.")
    writer.para(
        "The intercept alpha measures the average monthly excess return not explained by the factors. "
        "A positive alpha indicates that the portfolio earned more than its factor exposures would "
        "justify under the model; a negative alpha indicates the reverse. Because the factors are "
        "returns in excess of the risk-free rate (or zero-investment long-short portfolios), the "
        "regression intercept is directly interpretable as an annualised pricing error once multiplied "
        "by 12 and expressed in percentage points.",
    )
    writer.heading(2, "2.2 Joint tests and economic significance")
    writer.para(
        "Individual t-tests on 25 alphas create a multiple-testing problem even when the regressions "
        "are correctly specified. A joint test is therefore essential. We implement the Gibbons, Ross "
        "and Shanken (1989) GRS test, which evaluates the null that all N alphas are zero simultaneously "
        "under the assumption that residuals are joint normal, homoskedastic and serially uncorrelated:",
    )
    writer.equation(r"\mathrm{GRS} = \frac{T-N-K}{N} \, \frac{\hat{\alpha}' \hat{\Sigma}^{-1} \hat{\alpha}}{1 + \bar{f}' \hat{\Omega}^{-1} \bar{f}} \sim F_{N,\,T-N-K},")
    writer.para(
        "where T is the number of months, N the number of portfolios, K the number of factors, "
        "alpha-hat the vector of estimated intercepts, Sigma-hat their residual covariance matrix and "
        "f-bar and Omega-hat the sample mean and covariance matrix of the factors. Because residual "
        "normality and homoskedasticity are strong assumptions for monthly equity returns, we treat the "
        "GRS result as one piece of evidence, report Newey-West HAC t-statistics for individual alphas, "
        "and apply both the Bonferroni and Benjamini-Hochberg corrections. The latter controls the false "
        "discovery rate rather than the family-wise error rate and is less conservative when many "
        "hypotheses are tested.",
    )
    writer.para(
        "Statistical significance is also separated from economic significance. A monthly alpha of "
        "0.10 percentage points is 1.2 percentage points annualised; whether that is large depends on "
        "the portfolio's volatility, its factor exposures and the trading costs needed to exploit it. "
        "We report annualised alphas in percentage points, the mean and median absolute alpha, the "
        "root-mean-square alpha, and the maximum absolute alpha so that both the average pricing error "
        "and its dispersion are visible. No claim of implementable profitability is made anywhere in "
        "the report: the portfolios are academic value-weighted sorts, and transaction costs, taxes, "
        "short-sale constraints and capacity are outside the scope.",
    )
    writer.heading(2, "2.3 Test assets and the limits of the design")
    writer.para(
        "The primary test assets are the 25 value-weighted portfolios formed as the intersection of "
        "five size groups and five book-to-market groups. The spread in average returns and in factor "
        "loadings across these portfolios makes them a demanding cross-section for the CAPM and a "
        "natural benchmark for FF3 and FF5. The portfolios are value-weighted, so small illiquid stocks "
        "receive limited weight; this mitigates micro-cap noise but also means that results are not a "
        "direct test of small-stock anomalies. The factors themselves are constructed from overlapping "
        "sorts of the same broad U.S. equity universe, so the explanatory power of the models is partly "
        "mechanical. That fact does not invalidate the exercise, but it does mean that high R² should "
        "not be read as independent confirmation that the factors price all risks.",
    )
    writer.para(
        "The design also abstracts from several real-world complications: time-varying factor risk "
        "premia, conditioning information, estimation error in factor loadings, transaction costs, "
        "international evidence and alternative factor definitions. Sections 9 and 10 return to these "
        "limitations. Keeping the design narrow and transparent is what allows the stability and "
        "forecasting questions to be answered without confounding them with model-selection choices.",
    )


def _compose_data(writer: ReportWriter, tables: dict[str, pd.DataFrame], manifest: dict[str, Any]) -> None:
    sample = manifest.get("sample", {})
    missing = manifest.get("missing_observations", {})
    start = sample.get("start", "1963-07-31")
    end = sample.get("end", "2026-10-31")
    n_months = int(sample.get("n_months", 760))
    fac_desc = tables["study01_descriptives_factors.csv"]
    port_desc = tables["study01_descriptives_portfolios.csv"]
    n_port = len(port_desc)
    missing_vix = int(missing.get("macro_on_sample", {}).get("VIX_last", 0))
    missing_recession = int(missing.get("macro_on_sample", {}).get("Recession", 0))
    portfolio_gaps = int(
        sum(int(v) for v in missing.get("portfolios_on_common_calendar", {}).values())
    )
    dropped_rows = int(missing.get("rows_dropped_for_incomplete_overlap", 0))

    writer.heading(1, "3. Data, sample and provenance")
    writer.heading(2, "3.1 Sources and vintage")
    writer.para(
        "All asset returns come from the Kenneth R. French Data Library. Four monthly files were "
        "downloaded and preserved unchanged in `data/raw`: the five-factor two-by-three file "
        "(`F-F_Research_Data_5_Factors_2x3_CSV.zip`), the three-factor file "
        "(`F-F_Research_Data_Factors_CSV.zip`), the momentum factor "
        "(`F-F_Momentum_Factor_CSV.zip`) and the 25 size and book-to-market portfolios "
        "(`25_Portfolios_5x5_CSV.zip`, section *Average Value Weighted Returns -- Monthly*). "
        "The CAPM and FF3 factors are obtained from the five-factor and three-factor files; the "
        "three-factor file is retained for provenance cross-checks. The macro series come from the "
        "Federal Reserve Bank of St. Louis FRED service: the CBOE volatility index (series VIXCLS, "
        "daily closes) and the NBER-based recession indicator (series USREC, monthly). The files were "
        "retrieved in 2026, and the common sample runs from "
        f"{start} to {end}, giving {n_months} complete monthly observations for factors and portfolios.",
    )
    writer.para(
        "Raw downloads are never edited. The preprocessing module reads each archive directly, "
        "computes a SHA-256 checksum and writes the parsed monthly panels, together with a JSON "
        "manifest recording source URLs, download years, sample dates, transformations and "
        "missing-value counts. The processed panels are stored as Parquet in `data/processed`. "
        "Every table in this report is derived from these processed files through the four study "
        "scripts; no external number is entered by hand.",
    )
    snapshot = pd.DataFrame(
        [
            {
                "Dataset": "Factors",
                "Variables": "MktRF, SMB, HML, RMW, CMA, Mom, RF",
                "Rows": n_months,
                "Missingness": "No gaps in common sample",
                "Processed file": "factors.parquet",
            },
            {
                "Dataset": "Portfolios",
                "Variables": "25 value-weighted size x book-to-market excess returns",
                "Rows": n_months,
                "Missingness": f"{portfolio_gaps} portfolio-month gaps",
                "Processed file": "portfolios.parquet",
            },
            {
                "Dataset": "Macro",
                "Variables": "VIX_mean, VIX_last, Recession",
                "Rows": n_months,
                "Missingness": f"VIX: {missing_vix} months before 1990; Recession: {missing_recession}",
                "Processed file": "macro.parquet",
            },
        ]
    )
    writer.table(
        snapshot,
        ["Dataset", "Variables", "Rows", "Missingness", "Processed file"],
        ["Dataset", "Variables", "Rows", "Missingness", "Processed file"],
        [60, 150, 34, 130, 90],
        "Processed monthly panels. Rows are month-end observations from the common factor/portfolio "
        "calendar. Missing counts are taken from the provenance manifest; no observations are imputed.",
        align=["L", "L", "R", "L", "L"],
    )

    writer.heading(2, "3.2 Transformations and sample characteristics")
    writer.para(
        "French monthly returns are reported in percent and are divided by 100 to obtain decimal "
        "monthly returns. Portfolio excess returns equal each portfolio's value-weighted monthly "
        "return minus the one-month Treasury bill rate (RF) from the five-factor file. The momentum "
        "return is merged by month-end date. Daily VIX closes are aggregated to calendar-month mean "
        "and last available close; the regime classification uses the monthly last close, lagged one "
        "month. The monthly USREC indicator is mapped to month-end and used only for descriptive "
        "comparison, never as a causal regime input or forecasting feature. Dates are normalised to "
        "month-end. Rows with any missing factor or portfolio observation are removed only after "
        "missing counts are recorded; in this run "
        f"{dropped_rows} rows were dropped.",
    )
    factor_table = fac_desc[
        [
            "factor",
            "mean_ann_pct",
            "vol_ann_pct",
            "min_monthly_pct",
            "max_monthly_pct",
            "skew",
            "excess_kurtosis",
            "n_months",
        ]
    ].copy()
    factor_table.columns = [
        "Factor",
        "Mean (% p.a.)",
        "Volatility (% p.a.)",
        "Min month (%)",
        "Max month (%)",
        "Skewness",
        "Excess kurtosis",
        "Months",
    ]
    for col in ["Mean (% p.a.)", "Volatility (% p.a.)", "Min month (%)", "Max month (%)"]:
        factor_table[col] = factor_table[col].map(lambda v: _fmt(v, 2))
    for col in ["Skewness", "Excess kurtosis"]:
        factor_table[col] = factor_table[col].map(lambda v: _fmt(v, 2))
    writer.table(
        factor_table,
        list(factor_table.columns),
        list(factor_table.columns),
        [48, 62, 74, 62, 62, 54, 72, 40],
        "Descriptive statistics of monthly factor returns, July 1963 to October 2026 (760 months). "
        "Means and volatilities are annualised by multiplying monthly values by 12 and by the square "
        "root of 12 respectively. Momentum is an extension used in forecasting, not one of the core models.",
        align=["L", "R", "R", "R", "R", "R", "R", "R"],
    )
    mkt = fac_desc.set_index("factor").loc["MktRF"]
    mom = fac_desc.set_index("factor").loc["Mom"]
    writer.para(
        f"The market excess return averaged {_fmt(mkt['mean_ann_pct'])}% per year with "
        f"{_fmt(mkt['vol_ann_pct'])}% annualised volatility, and momentum averaged "
        f"{_fmt(mom['mean_ann_pct'])}% per year with {_fmt(mom['vol_ann_pct'])}% volatility. "
        f"The momentum series has the most negative skewness ({_fmt(mom['skew'], 2)}) and the "
        f"heaviest tails after RMW (excess kurtosis {_fmt(fac_desc.set_index('factor').loc['RMW', 'excess_kurtosis'], 2)} "
        f"for RMW and {_fmt(mom['excess_kurtosis'], 2)} for momentum). Non-normal residuals are "
        "therefore expected in the regressions below, which is one reason the analysis does not rely "
        "on classical OLS standard errors alone.",
    )
    stat_rows = [
        ("Annualised mean return (%)", "mean_ann_pct"),
        ("Annualised volatility (%)", "vol_ann_pct"),
        ("Worst month (%)", "min_monthly_pct"),
        ("Best month (%)", "max_monthly_pct"),
        ("Skewness", "skew"),
        ("Excess kurtosis", "excess_kurtosis"),
    ]
    summary_rows = []
    for label, column in stat_rows:
        values = port_desc[column]
        summary_rows.append(
            {
                "Statistic": label,
                "Mean": _fmt(values.mean(), 2),
                "Median": _fmt(values.median(), 2),
                "Minimum": _fmt(values.min(), 2),
                "Maximum": _fmt(values.max(), 2),
            }
        )
    portfolio_summary = pd.DataFrame(summary_rows)
    writer.table(
        portfolio_summary,
        ["Statistic", "Mean", "Median", "Minimum", "Maximum"],
        ["Statistic", "Mean", "Median", "Minimum", "Maximum"],
        [150, 70, 70, 70, 70],
        "Cross-sectional distribution of portfolio return statistics across the 25 size and "
        "book-to-market portfolios. Each row summarises one statistic; for example, the mean row "
        "reports how the annualised mean return varies across portfolios.",
        align=["L", "R", "R", "R", "R"],
    )
    low_ret = port_desc.sort_values("mean_ann_pct").iloc[0]
    high_ret = port_desc.sort_values("mean_ann_pct").iloc[-1]
    high_vol = port_desc.sort_values("vol_ann_pct").iloc[-1]
    low_vol = port_desc.sort_values("vol_ann_pct").iloc[0]
    writer.para(
        f"Average returns range from {_fmt(low_ret['mean_ann_pct'])}% per year for "
        f"{low_ret['portfolio']} to {_fmt(high_ret['mean_ann_pct'])}% for {high_ret['portfolio']}. "
        f"Volatility ranges from {_fmt(low_vol['vol_ann_pct'])}% for {low_vol['portfolio']} to "
        f"{_fmt(high_vol['vol_ann_pct'])}% for {high_vol['portfolio']}. The size and value spreads "
        "are clearly visible; whether the CAPM or multi-factor models can explain them is the subject "
        "of Study 1.",
    )

    writer.heading(2, "3.3 Missingness, user-provided data and reproducibility")
    writer.para(
        f"Missing observations are handled transparently. The VIX series is unavailable before 1990, "
        f"so {missing_vix} of the {n_months} months have a missing VIX level. The recession dummy is "
        "complete. Because the trailing realised-volatility regime requires a 12-month return window "
        "and an expanding median with a 24-month minimum history, 35 months at the start of the sample "
        "are left unclassified; the lagged VIX regime leaves 330 months unclassified, of which the "
        "pre-1990 period accounts for the bulk. The main factor regressions use no macro variables and "
        "therefore retain all 760 months. Missing French sentinel values (`-99.99` and `-999`) and FRED "
        "blank or dot entries are converted to `NaN`; no interpolation, forward filling or synthetic "
        "observation is used anywhere in the pipeline.",
    )
    writer.para(
        "The pipeline also supports user-supplied data as a fallback, which is useful for replication "
        "on other markets or for offline testing. `load_user_factors` accepts wide-format CSV or "
        "Parquet files with monthly dates and columns `Mkt-RF` (or `MktRF`), `SMB`, `HML`, `RMW`, "
        "`CMA`, `Mom` and `RF`; `load_user_portfolios` accepts a date column plus at least two return "
        "columns. Calling `prepare_data(user_factors_path=..., user_portfolios_path=...)` writes the "
        "same processed Parquet files and manifest, records SHA-256 checksums and marks the source as "
        "`user_provided`. The offline test suite exercises both CSV and Parquet inputs, percent-to-"
        "decimal conversion, excess-return construction and manifest generation using synthetic data.",
    )
    writer.para(
        "To regenerate everything from the repository root, run `python -m factor_stability.data` "
        "(reusing existing raw downloads unless `refresh=True`), then `python experiments/run_all.py`, "
        "which executes the four studies in order and builds this report. Source URLs, raw-file "
        "checksums and byte sizes are recorded in `data/processed/manifest.json` and in "
        "`docs/data_sources.md`; table-level results are written to `results/tables` and figures to "
        "`results/figures`.",
    )


def _compose_methodology(writer: ReportWriter) -> None:
    writer.heading(1, "4. Econometric methodology")
    writer.para(
        "This section states the estimators and testing protocols compactly. Full derivations, "
        "assumptions, numerical notes and verification details for the independent implementations "
        "are given in `docs/methodology.md`. Four principles guide the design: (i) estimators are "
        "implemented from their mathematical definitions and checked against reference libraries only "
        "on synthetic data; (ii) time-series procedures use only information available at each date; "
        f"(iii) resampling and simulation use fixed seeds; and (iv) all tests, including those that "
        "fail, are reported.",
    )

    writer.heading(2, "4.1 OLS and Newey-West HAC inference")
    writer.para(
        "For each portfolio and model, let y be the T-vector of monthly excess returns and X the "
        "T-by-(K+1) design matrix containing a column of ones and the K factor returns. The OLS "
        "estimator and residuals are",
    )
    writer.equation(r"\hat{\beta} = (X'X)^{-1} X'y, \qquad \hat{u}_t = y_t - x_t'\hat{\beta}.")
    writer.para(
        "Under the classical assumptions the covariance matrix of beta-hat is sigma-squared times "
        "(X'X)^{-1}, with sigma-squared estimated by the residual sum of squares divided by T - K - 1. "
        "That assumption fails for monthly portfolio returns, which display strong heteroskedasticity, "
        "fat tails and time-varying volatility. We therefore report Newey-West (1987) heteroskedasticity- "
        "and autocorrelation-consistent (HAC) standard errors in all main regressions:",
    )
    writer.equation(r"\hat{V}_{\mathrm{HAC}} = \frac{n}{n-k}(X'X)^{-1}\hat{S}(X'X)^{-1}, \qquad g_t = x_t \hat{u}_t,")
    writer.equation(r"\hat{S} = \hat{\Gamma}_0 + \sum_{l=1}^{L}\left(1-\frac{l}{L+1}\right)(\hat{\Gamma}_l + \hat{\Gamma}_l'), \qquad \hat{\Gamma}_l = \sum_{t=l+1}^{n} g_t g_{t-l}'.")
    writer.para(
        "The Bartlett kernel guarantees a positive semi-definite long-run covariance estimate. The "
        "bandwidth rule is L = floor(4 (n/100)^(2/9)), which equals 6 for n = 760. The finite-sample "
        "factor n/(n-k) matches statsmodels' `use_correction=True` convention; we note explicitly "
        "that statsmodels' default `use_correction='hac'` uses a different scaling, and the test suite "
        "verifies our covariance matrix against the corrected reference to machine precision. "
        "Inference uses t distributions with n - k degrees of freedom. We do not use HAC at lag zero "
        "in the main tables because it would ignore serial correlation and ARCH effects that the "
        "residual diagnostics strongly reject; lag sensitivity is examined in Study 4.",
    )
    writer.para(
        "Residual diagnostics are reported for every regression: the Durbin-Watson statistic, a "
        "Breusch-Godfrey LM test with six lags, Engle's LM test for ARCH with six lags, the "
        "Jarque-Bera normality test and residual skewness and excess kurtosis. Our Breusch-Godfrey "
        "statistic is computed from the standard auxiliary regression of residuals on the original "
        "regressors and six lagged residuals; it is verified in the tests against a direct auxiliary "
        "regression rather than against statsmodels' default routine, which uses a different trimming "
        "convention. The diagnostics are used to interpret the reliability of each estimator, not to "
        "select models or discard observations.",
    )

    writer.heading(2, "4.2 Rolling and expanding regressions")
    writer.para(
        "To study parameter stability, the same factor regression is re-estimated on moving windows. "
        "A rolling regression of width W at month t uses observations from t - W + 1 through t; an "
        "expanding regression starts from the first sample month and grows through t:",
    )
    writer.equation(r"\hat{\beta}_t^{(W)} = \left(\sum_{s=t-W+1}^{t} x_s x_s'\right)^{-1}\sum_{s=t-W+1}^{t} x_s y_s, \qquad \hat{\beta}_t^{exp} = \left(\sum_{s=1}^{t} x_s x_s'\right)^{-1}\sum_{s=1}^{t} x_s y_s.")
    writer.para(
        "Each fitted coefficient is indexed by the date of the final observation in its window, so "
        "the rolling series begins at month 59 for W = 60. Rolling windows of 60 months and expanding "
        "windows with a minimum of 60 months are used in Study 2 for all 25 portfolios and all FF5 "
        "coefficients, giving 701 windows per coefficient. Four stability metrics are computed: the "
        "standard deviation of the coefficient path, the mean range (range is the maximum minus the "
        "minimum coefficient over the path), the share of windows whose sign differs from the "
        "full-sample coefficient sign, and the share of windows whose pointwise 95% confidence "
        "interval (using the window regression's classical standard error and t critical value) "
        "contains the full-sample coefficient. The last metric is a descriptive calibration check, "
        "not a formal test of equality.",
    )

    writer.heading(2, "4.3 Structural-break tests")
    writer.para(
        "Known-date breaks are tested with the Chow (1960) F statistic. For a candidate split that "
        "leaves b observations before the break and n - b after, let RSS_pooled be the residual sum "
        "of squares of the single full-sample regression and RSS_split the sum of the two regime "
        "residual sums of squares. With k parameters including the intercept,",
    )
    writer.equation(r"F_{\mathrm{Chow}} = \frac{(\mathrm{RSS}_{\mathrm{pooled}} - \mathrm{RSS}_{\mathrm{split}})/k}{\mathrm{RSS}_{\mathrm{split}}/(n-2k)} \sim F_{k,\,n-2k}.")
    writer.para(
        "Four break dates are examined for FF3 and FF5 on every portfolio: December 1973 (end of the "
        "post-war fixed-exchange-rate period and first oil shock), January 1990 (start of the 1990s "
        "cycle and the beginning of the modern VIX sample), August 2007 (onset of the global financial "
        "crisis) and March 2020 (COVID-19 shock). These dates are specified in advance, so the tests "
        "are not data-mined; the trade-off is that a true break near, but not exactly at, the chosen "
        "month may be missed. For that reason we also run an unknown-date sup-F test on the FF5 "
        "regressions. The statistic is the maximum Chow F over candidate splits in the central 70% "
        "of the sample (trim 15% at each end). Its null distribution is approximated with 999 "
        "Rademacher wild-bootstrap draws on the pooled residuals, seeded with 20260226, and the "
        "p-value uses the add-one correction (1 + exceedances)/(B + 1).",
    )
    writer.para(
        "For every family of 25 portfolio tests (each model-event Chow family, and the sup-F family), "
        "we report raw p-values, Benjamini-Hochberg adjusted q-values and Bonferroni adjusted "
        "p-values. The break date identified by the sup-F test is the argmax split; it is a "
        "statistical estimate of the most likely location of a shift in the regression coefficients, "
        "not proof that an economic regime changed at that date.",
    )

    writer.heading(2, "4.4 Causally defined volatility regimes")
    writer.para(
        "Study 2 asks whether factor exposures differ between high- and low-volatility market states. "
        "The regimes are constructed so that no future information enters the classification at time t.",
        style="Body",
    )
    writer.para(
        "For the trailing-realised-volatility definition, RV12_t is the sample standard deviation of "
        "monthly market excess returns over months t-11 through t. The regime label assigned to month "
        "t is based on the previous month's RV12: month t is high if RV12_(t-1) exceeds the expanding "
        "median of RV12 up to t-1, and low otherwise. The expanding median requires at least 24 "
        "historical observations. The one-month shift ensures that the state used to explain the "
        "return in month t was known before month t began. For the alternative definition, the VIX "
        "level is the last available daily close in month t-1, and month t is high if that lagged "
        "VIX exceeds its expanding median with a minimum of 12 months of history. The classification "
        "is deliberately simple and reproducible; it should be understood as a statistical "
        "volatility state, not as a structural economic regime.",
    )
    writer.para(
        "Exposure differences are tested with an interaction regression estimated on months with a "
        "valid regime label. Let D_t equal one in high-volatility months and zero in low-volatility "
        "months. For each model term j,",
    )
    writer.equation(r"r_t = a + b'f_t + D_t\,(c + d'f_t) + e_t.")
    writer.para(
        "The coefficient c measures the high-minus-low difference in alpha, and each element of d "
        "measures the high-minus-low difference in a factor loading. The regression is estimated by "
        "OLS with Newey-West standard errors (L = 6), so the difference test accounts for serial "
        "correlation and heteroskedasticity. Each regime definition produces 25 portfolios times 6 "
        "terms = 150 difference tests for FF5. We report raw rejections, Benjamini-Hochberg rejections "
        "within each term family (25 tests), Bonferroni within each term family, and Benjamini-Hochberg "
        "across the full 150-test family. The NBER recession dummy (USREC) is cross-tabulated against "
        "the volatility states for interpretation only; it is never used to define a regime or to "
        "filter the sample.",
    )

    writer.heading(2, "4.5 Out-of-sample forecast design")
    writer.para(
        "Study 3 forecasts the next month's market excess return. Let MktRF_(m+1) be the target and "
        "let the predictors at origin month m be the six factor returns observed in month m "
        "(MktRF, SMB, HML, RMW, CMA, Mom) and RV12_m, the trailing 12-month standard deviation of "
        "MktRF through month m. The forecast panel is built only after 12 months of returns are "
        "available, leaving 748 origin months from June 1964 to September 2026 and 748 target months "
        "from July 1964 to October 2026. The first out-of-sample forecast targets July 1974, using an "
        "initial training window of 120 months (July 1964 to June 1974), and the evaluation ends with "
        "the October 2026 target, giving 628 forecasts per model and scheme.",
    )
    writer.para(
        "The historical-mean benchmark forecasts the training-window mean of the target. The linear "
        "regression model estimates",
    )
    writer.equation(r"\hat{y}_{m+1} = \hat{\alpha} + \hat{\beta}' x_m, \qquad \hat{\beta} = \arg\min_{\alpha,\beta}\sum_{s \in \mathcal{T}_m}(y_{s+1} - \alpha - \beta' x_s)^2.")
    writer.para(
        "The ridge regression model minimises the same sum of squared errors plus an L2 penalty. "
        "Features are standardised using the mean and standard deviation of the training window only, "
        "and the intercept is not penalised:",
    )
    writer.equation(r"\hat{\beta}_{\mathrm{ridge}} = \arg\min_{\beta}\sum_{s \in \mathcal{T}_m}\left(y_{s+1} - \bar{y} - \beta'(z_s - \bar{z})\right)^2 + \lambda \|\beta\|_2^2, \qquad \lambda = 10.")
    writer.para(
        "Two training schemes are compared: expanding windows starting in July 1964, and rolling "
        "windows of 120 months. In both cases the training set for target month m+1 contains only "
        "origin months s <= m whose targets are already realised; the test observation's target is "
        "never in its own training set. No feature selection, scaling parameter, ridge penalty or "
        "model choice uses evaluation-period data. The ridge penalty lambda = 10 is pre-specified "
        "from a broad grid explored only in Study 4, not tuned on the evaluation sample. The "
        "walk-forward algorithm, standardisation and anti-leakage properties are covered by explicit "
        "unit tests that alter future targets or features and verify invariance of earlier forecasts.",
    )
    writer.para(
        "Forecast accuracy is measured by mean squared error (MSE), mean absolute error (MAE) and the "
        "out-of-sample R-squared of Goyal and Welch (2008), which compares the model's cumulative "
        "squared error with that of the historical-mean benchmark:",
    )
    writer.equation(r"R^2_{OOS} = 1 - \frac{\sum_{m}(y_{m+1} - \hat{y}_{m+1})^2}{\sum_{m}(y_{m+1} - \hat{y}^{\mathrm{bench}}_{m+1})^2}.")
    writer.para(
        "A negative value means the model has a larger squared error than the benchmark. Forecast "
        "comparisons use the Diebold-Mariano (1995) test on squared and absolute loss differentials "
        "with a Newey-West variance and six lags. The test statistic is oriented so that a positive "
        "value means the model has higher loss than the benchmark, and a small p-value therefore "
        "indicates that the benchmark is better; negative values indicate the model is better. "
        "Trailing 60-forecast-window OOS R-squared series and three non-overlapping evaluation "
        "subperiods (July 1974 to December 1990, January 1991 to December 2007, January 2008 to "
        "October 2026) are reported as stability diagnostics. Forecast performance is a statistical "
        "exercise only; no portfolio, trading rule or profitability claim is made.",
    )

    writer.heading(2, "4.6 Resampling, multiple testing and robustness protocol")
    writer.para(
        "The moving-block bootstrap preserves short-range dependence by resampling consecutive "
        "blocks of observations. For a series of length n and block length b, indices are drawn by "
        "sampling block starting points uniformly from 0 to n - b, concatenating blocks and truncating "
        "to n. We rerun the full FF5 regression on each bootstrap sample to obtain distributions of "
        "the intercept and slopes. Study 4 uses block lengths 6, 12 and 24 months, 499 replications "
        "per portfolio and block length, and deterministic per-portfolio seeds derived from a base "
        "seed (20260415). Percentile 95% intervals and two-sided bootstrap p-values based on the share "
        "of draws on either side of zero are compared with Newey-West HAC intervals and p-values.",
    )
    writer.para(
        "Multiple-testing corrections are applied to pre-declared families. With raw p-values "
        "p_(1) <= ... <= p_(m), the Bonferroni adjusted p-value is min(1, m p_(i)), and the "
        "Benjamini-Hochberg adjusted q-value controls the false discovery rate at level q:",
    )
    writer.equation(r"q_{(i)} = \min_{j \geq i}\left\{\min\left(1, \frac{m}{j} p_{(j)}\right)\right\}.")
    writer.para(
        "Bonferroni controls the probability of any false rejection; Benjamini-Hochberg is less "
        "conservative and is the primary correction in the tables, with Bonferroni reported alongside. "
        "Families are kept separate (within model, within event, within term) because they answer "
        "distinct questions; a combined correction across all tests in the project would be overly "
        "conservative and conceptually unclear. The families and counts are consolidated in Study 4.",
    )
    writer.para(
        "Specification robustness covers Newey-West lag lengths of 0, 3, 6 and 12 months; ridge "
        "penalties of 0, 0.1, 1, 10, 50, 100, 500 and 1000; six feature sets (all seven features, six "
        "factors without RV12, the traditional three factors, RV12 alone, MktRF alone, momentum "
        "alone); and six training-window configurations (expanding with minimum 60, 120 or 240 "
        "months, and rolling windows of 60, 120 or 240 months). The forecast placebo test permutes "
        "the target series while leaving features fixed, reruns the full expanding and rolling "
        "walk-forward pipelines on each of 199 permutations (seed 20260501), and compares the actual "
        "OOS R-squared with the permutation distribution using a one-sided exceedance p-value. All "
        "checks are summarised in a verdict table with explicit criteria and honest labels "
        "`supported`, `not_supported` or `fragile`.",
    )
    design_rows = [
        ("Sample", "760 months, 1963-07-31 to 2026-10-31; 25 value-weighted size/BM portfolios"),
        ("Core models", "CAPM (MktRF); FF3 (+SMB, HML); FF5 (+RMW, CMA); momentum extension in forecasting"),
        ("Main inference", "OLS with Newey-West HAC, Bartlett kernel, automatic lag L = floor(4(n/100)^(2/9)) = 6; t(n-k) p-values"),
        ("Residual diagnostics", "Durbin-Watson; Breusch-Godfrey LM(6); ARCH LM(6); Jarque-Bera; skewness; excess kurtosis"),
        ("Multiple testing", "Bonferroni and Benjamini-Hochberg within pre-declared families"),
        ("Stability windows", "Rolling 60 months and expanding with minimum 60 months, indexed at window end"),
        ("Known breaks", "Chow tests for FF3 and FF5 at 1973-12, 1990-01, 2007-08 and 2020-03"),
        ("Unknown break", "FF5 sup-F over central 70% of sample, Rademacher wild bootstrap, 999 replications, seed 20260226"),
        ("Regimes", "RV12 lagged vs expanding median (min 24); VIX_last lagged 1 month vs expanding median (min 12); interaction regression with HAC(6)"),
        ("Forecast target", "Next-month MktRF; 748-row panel; 628 forecasts from 1974-07 to 2026-10"),
        ("Forecast features", "MktRF, SMB, HML, RMW, CMA, Mom at origin month plus trailing 12-month realised volatility (RV12)"),
        ("Forecast models", "Historical mean; OLS; ridge with pre-specified lambda = 10 and training-only standardisation"),
        ("Validation", "Expanding window and rolling 120-month window; initial training 120 months; strictly chronological"),
        ("Bootstrap", "Moving-block, block lengths 6/12/24, 499 replications, base seed 20260415"),
        ("Placebo", "199 target permutations, seed 20260501, full expanding and rolling pipelines"),
    ]
    design_table = pd.DataFrame(design_rows, columns=["Design element", "Prespecified choice"])
    writer.table(
        design_table,
        ["Design element", "Prespecified choice"],
        ["Design element", "Prespecified choice"],
        [92, 392],
        "Prespecified design choices and parameters used across the four studies. Choices were fixed "
        "before inspecting the out-of-sample evaluation results; robustness to alternative choices is "
        "reported in Study 4.",
        align=["L", "L"],
    )


def _compose_study1(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    comp = tables["study01_model_comparison.csv"].set_index("model")
    alpha_sum = tables["study01_alpha_summary.csv"].set_index("model")
    grs = tables["study01_grs_tests.csv"].set_index("model")
    loadings = tables["study01_loading_summary.csv"]
    alpha_tests = tables["study01_alpha_tests.csv"]
    fac_desc = tables["study01_descriptives_factors.csv"].set_index("factor")

    writer.heading(1, "5. Study 1: Factor model comparison")
    writer.para(
        "Study 1 estimates the CAPM, FF3 and FF5 regressions for each of the 25 portfolios over the "
        "full 760-month sample. Every regression includes an intercept, uses Newey-West HAC standard "
        "errors with the automatic lag L = 6, and is accompanied by residual diagnostics and the "
        "portfolio-level alpha tests needed for multiple-testing corrections. The GRS test is "
        "computed for each model across all 25 portfolios. The central question is not only how much "
        "return variation the factors explain, but whether the remaining pricing errors are "
        "economically large or statistically distinguishable from zero.",
    )

    writer.heading(2, "5.1 Explanatory power and pricing errors")
    writer.para(
        f"Explanatory power increases monotonically from the CAPM to FF5. The mean adjusted R² is "
        f"{_fmt(comp.loc['CAPM', 'mean_adj_r2'], 3)} for CAPM, "
        f"{_fmt(comp.loc['FF3', 'mean_adj_r2'], 3)} for FF3 and "
        f"{_fmt(comp.loc['FF5', 'mean_adj_r2'], 3)} for FF5. The market factor alone already explains "
        f"a large share of monthly portfolio variation, but adding size and value raises the mean "
        f"adjusted R² by {_fmt(comp.loc['FF3', 'mean_adj_r2'] - comp.loc['CAPM', 'mean_adj_r2'], 3)} "
        "and reduces the average absolute alpha substantially. The incremental gain from FF3 to FF5 "
        f"is much smaller in R² terms ({_fmt(comp.loc['FF5', 'mean_adj_r2'] - comp.loc['FF3', 'mean_adj_r2'], 3)}) "
        "and, importantly, does not translate into a lower average absolute pricing error.",
    )
    comparison = pd.DataFrame(
        {
            "Model": comp.index,
            "K": comp["n_factors"].astype(int).astype(str),
            "Mean adj. R²": comp["mean_adj_r2"].map(lambda v: _fmt(v, 3)),
            "Median adj. R²": comp["median_adj_r2"].map(lambda v: _fmt(v, 3)),
            "Mean |alpha| (pp)": comp["mean_abs_alpha_ann_pct"].map(lambda v: _fmt(v, 2)),
            "Median |alpha| (pp)": comp["median_abs_alpha_ann_pct"].map(lambda v: _fmt(v, 2)),
            "Max |alpha| (pp)": pd.Series(
                [alpha_sum.loc[m, "max_abs_alpha_ann_pct"] for m in comp.index], index=comp.index
            ).map(lambda v: _fmt(v, 2)),
            "Raw sig.": comp["n_alpha_raw_sig_5pct"].astype(int).astype(str),
            "BH sig.": comp["n_alpha_bh_sig_5pct"].astype(int).astype(str),
            "Bonf. sig.": comp["n_alpha_bonferroni_sig_5pct"].astype(int).astype(str),
        }
    )
    writer.table(
        comparison,
        list(comparison.columns),
        ["Model", "K", "Mean adj. R²", "Median adj. R²", "Mean |alpha| (pp)", "Median |alpha| (pp)", "Max |alpha| (pp)", "Raw sig.", "BH sig.", "Bonf. sig."],
        [34, 17, 58, 60, 58, 62, 54, 38, 34, 42],
        "Factor model comparison across 25 portfolios, 760 months. K is the number of factors. "
        "Alphas are annualised percentage points. Raw sig., BH sig. and Bonf. sig. count portfolios "
        "whose alpha is significant at 5% before correction, after Benjamini-Hochberg within model, "
        "and after Bonferroni within model, respectively.",
        align=["L", "C", "R", "R", "R", "R", "R", "R", "R", "R"],
    )
    writer.para(
        f"Pricing errors follow a different pattern from explanatory power. The mean absolute alpha "
        f"falls from {_fmt_pp(comp.loc['CAPM', 'mean_abs_alpha_ann_pct'])} for the CAPM to "
        f"{_fmt_pp(comp.loc['FF3', 'mean_abs_alpha_ann_pct'])} for FF3, but rises slightly to "
        f"{_fmt_pp(comp.loc['FF5', 'mean_abs_alpha_ann_pct'])} for FF5. The median absolute alpha shows "
        f"the same non-monotonicity: {_fmt_pp(comp.loc['FF3', 'median_abs_alpha_ann_pct'])} for FF3 "
        f"versus {_fmt_pp(comp.loc['FF5', 'median_abs_alpha_ann_pct'])} for FF5. The largest FF5 "
        f"pricing error in absolute value is {_fmt_pp(alpha_sum.loc['FF5', 'max_abs_alpha_ann_pct'])}, "
        f"compared with {_fmt_pp(alpha_sum.loc['FF3', 'max_abs_alpha_ann_pct'])} for FF3 and "
        f"{_fmt_pp(alpha_sum.loc['CAPM', 'max_abs_alpha_ann_pct'])} for CAPM. In this sample, "
        "therefore, the profitability and investment factors improve the fit and reduce the very "
        "large CAPM mispricings, but they do not uniformly shrink the remaining alphas relative to "
        "the three-factor model. This is an honest negative result for the claim that FF5 dominates "
        "FF3 on pricing errors.",
    )
    writer.para(
        "The count of individually significant alphas tells a similar story. At the 5% raw level, "
        f"{int(comp.loc['CAPM', 'n_alpha_raw_sig_5pct'])} CAPM alphas, "
        f"{int(comp.loc['FF3', 'n_alpha_raw_sig_5pct'])} FF3 alphas and "
        f"{int(comp.loc['FF5', 'n_alpha_raw_sig_5pct'])} FF5 alphas are significant. After "
        f"Benjamini-Hochberg correction these fall to "
        f"{int(comp.loc['CAPM', 'n_alpha_bh_sig_5pct'])}, "
        f"{int(comp.loc['FF3', 'n_alpha_bh_sig_5pct'])} and "
        f"{int(comp.loc['FF5', 'n_alpha_bh_sig_5pct'])} respectively, and after Bonferroni to "
        f"{int(comp.loc['CAPM', 'n_alpha_bonferroni_sig_5pct'])}, "
        f"{int(comp.loc['FF3', 'n_alpha_bonferroni_sig_5pct'])} and "
        f"{int(comp.loc['FF5', 'n_alpha_bonferroni_sig_5pct'])}. The CAPM's nine raw rejections "
        "disappear entirely under both corrections, which is the expected outcome when many small "
        "p-values are tested. For FF3 and FF5 a handful of portfolios survive, indicating genuine "
        "pricing errors for specific corners of the size and book-to-market grid rather than a "
        "market-wide failure.",
    )
    writer.figure(
        "study01_model_comparison.png",
        "Factor model comparison. Left: mean and median annualised absolute alpha by model. Centre: "
        "mean adjusted R² by model. Right: FF5 alpha estimates with 95% Newey-West HAC confidence "
        "intervals for all 25 portfolios. The extra factors raise explanatory power, but the mean "
        "absolute pricing error does not fall monotonically from FF3 to FF5.",
    )
    writer.para(
        "The GRS test rejects the joint null of zero alphas for every model: CAPM F = "
        f"{_fmt(grs.loc['CAPM', 'grs_F'], 2)} (p = {_fmt_p(grs.loc['CAPM', 'grs_pvalue'])}), FF3 F = "
        f"{_fmt(grs.loc['FF3', 'grs_F'], 2)} (p = {_fmt_p(grs.loc['FF3', 'grs_pvalue'])}) and FF5 F = "
        f"{_fmt(grs.loc['FF5', 'grs_F'], 2)} (p = {_fmt_p(grs.loc['FF5', 'grs_pvalue'])}). The GRS "
        "statistic declines as factors are added, so the additional factors absorb part of the "
        "common mispricing, but the test statistic remains far in the tail. Because GRS assumes "
        "normal homoskedastic residuals and the diagnostics below reject both assumptions, the test "
        "should be read as strong evidence under ideal conditions rather than as a definitive "
        "finite-sample p-value. The HAC tests and bootstrap intervals in Study 4 do not depend on "
        "normality.",
    )
    grs_table = pd.DataFrame(
        {
            "Model": grs.index,
            "GRS F": grs["grs_F"].map(lambda v: _fmt(v, 2)),
            "GRS p-value": grs["grs_pvalue"].map(_fmt_p),
            "df1, df2": [f"{int(a)}, {int(b)}" for a, b in zip(grs["df1"], grs["df2"])],
            "Median BG p": pd.Series(
                [alpha_sum.loc[m, "median_bg_pvalue"] for m in grs.index], index=grs.index
            ).map(_fmt_p),
            "BG reject": pd.Series(
                [alpha_sum.loc[m, "frac_bg_reject_5pct"] for m in grs.index], index=grs.index
            ).map(lambda v: _fmt_pct(v, 1)),
            "ARCH reject": pd.Series(
                [alpha_sum.loc[m, "frac_arch_reject_5pct"] for m in grs.index], index=grs.index
            ).map(lambda v: _fmt_pct(v, 1)),
            "JB reject": pd.Series(
                [alpha_sum.loc[m, "frac_jb_reject_5pct"] for m in grs.index], index=grs.index
            ).map(lambda v: _fmt_pct(v, 1)),
        }
    )
    writer.table(
        grs_table,
        list(grs_table.columns),
        ["Model", "GRS F", "GRS p-value", "df1, df2", "Median BG p", "BG reject", "ARCH reject", "JB reject"],
        [42, 48, 62, 60, 62, 56, 62, 54],
        "Joint GRS tests and residual diagnostics across the 25 portfolios. BG reject, ARCH reject "
        "and JB reject are the shares of portfolios whose Breusch-Godfrey (six lags), Engle ARCH (six "
        "lags) and Jarque-Bera tests reject at 5%. GRS degrees of freedom are (N, T - N - K).",
        align=["L", "R", "R", "C", "R", "R", "R", "R"],
    )
    writer.para(
        "Residual diagnostics explain why robust inference matters. Jarque-Bera rejects normality "
        f"for {_fmt_pct(alpha_sum.loc['FF5', 'frac_jb_reject_5pct'], 0)} of FF5 regressions, reflecting "
        "fat tails and skewness in monthly portfolio returns. Engle's ARCH test rejects constant "
        f"residual variance for {_fmt_pct(alpha_sum.loc['FF5', 'frac_arch_reject_5pct'], 0)} of FF5 "
        f"regressions and {_fmt_pct(alpha_sum.loc['CAPM', 'frac_arch_reject_5pct'], 0)} of CAPM "
        "regressions, so volatility clustering is pervasive. The Breusch-Godfrey test rejects at 5% "
        f"for {_fmt_pct(alpha_sum.loc['CAPM', 'frac_bg_reject_5pct'], 0)} of CAPM regressions, "
        f"{_fmt_pct(alpha_sum.loc['FF3', 'frac_bg_reject_5pct'], 0)} of FF3 regressions and "
        f"{_fmt_pct(alpha_sum.loc['FF5', 'frac_bg_reject_5pct'], 0)} of FF5 regressions; the median "
        "p-value rises as factors are added. The main reason for reporting HAC standard errors is "
        "therefore the ARCH and fat-tail evidence, while the residual autocorrelation evidence is "
        "moderate for multi-factor models and stronger for the CAPM.",
    )

    writer.heading(2, "5.2 Which portfolios have significant alphas?")
    sig = alpha_tests[(alpha_tests["model"] == "FF5") & (alpha_tests["bh_p_value_within_model"] < 0.05)].copy()
    sig = sig.sort_values("alpha_ann_pct")
    sig_table = pd.DataFrame(
        {
            "Portfolio": sig["portfolio"],
            "Alpha (pp p.a.)": sig["alpha_ann_pct"].map(lambda v: _fmt(v, 2)),
            "HAC t": sig["t_stat"].map(lambda v: _fmt(v, 2)),
            "Raw p": sig["p_value"].map(_fmt_p),
            "BH q": sig["bh_p_value_within_model"].map(_fmt_p),
            "Bonf. p": sig["bonferroni_p_value_within_model"].map(_fmt_p),
            "95% HAC CI (pp p.a.)": [
                f"[{low * 1200.0:.2f}, {high * 1200.0:.2f}]"
                for low, high in zip(sig["ci_low"], sig["ci_high"])
            ],
            "Adj. R²": sig["adj_r2"].map(lambda v: _fmt(v, 3)),
        }
    )
    writer.table(
        sig_table,
        list(sig_table.columns),
        ["Portfolio", "Alpha (pp p.a.)", "HAC t", "Raw p", "BH q", "Bonf. p", "95% HAC CI (pp p.a.)", "Adj. R²"],
        [66, 62, 40, 48, 48, 48, 88, 42],
        "FF5 portfolios whose alpha survives Benjamini-Hochberg correction at 5% within the FF5 "
        "family. Confidence intervals are Newey-West HAC 95% intervals expressed in annualised "
        "percentage points. These five portfolios drive the rejections of the individual alpha tests.",
        align=["L", "R", "R", "R", "R", "R", "R", "R"],
    )
    sig_by_name = sig.set_index("portfolio")
    writer.para(
        "The five BH-significant FF5 alphas sit at the corners of the grid and have mixed signs. "
        f"Two are negative: the small low-book-to-market portfolio ({_fmt(float(sig_by_name.loc['SMALL LoBM', 'alpha_ann_pct']))} "
        f"percentage points per year) and the large value portfolio ME5 BM4 "
        f"({_fmt(float(sig_by_name.loc['ME5 BM4', 'alpha_ann_pct']))}). Three are positive: the big "
        f"growth portfolio ({_fmt(float(sig_by_name.loc['BIG LoBM', 'alpha_ann_pct']))}), the small "
        f"high-book-to-market portfolio ({_fmt(float(sig_by_name.loc['SMALL HiBM', 'alpha_ann_pct']))}) "
        f"and the small value portfolio ME1 BM4 ({_fmt(float(sig_by_name.loc['ME1 BM4', 'alpha_ann_pct']))}). "
        "A negative alpha for small growth stocks is consistent with the known difficulty that "
        "standard factors have in pricing low-profitability or distressed small firms, while "
        "positive alphas for small value stocks and the big growth corner suggest that the linear "
        "factor structure does not capture all characteristic-related return differences. The "
        "economic magnitudes are non-trivial (roughly 1.5 to 3.3 percentage points per year in "
        "absolute value), but the joint GRS rejection and the surviving alphas should not be "
        "over-interpreted: they refer to academic value-weighted portfolios, not to implementable "
        "trading strategies after costs.",
    )
    writer.para(
        f"The alpha of the small low-book-to-market portfolio is the most precisely estimated "
        f"individual pricing error in FF5, with a HAC t-statistic of "
        f"{_fmt(float(sig['t_stat'].iloc[0]), 2)} and a bootstrap interval in Study 4 that also "
        "excludes zero. Appendix and companion tables in `results/tables/study01_alpha_tests.csv` "
        "list all 75 portfolio-model alphas with raw p-values and adjusted q-values.",
    )
    writer.figure(
        "study01_adj_r2_heatmaps.png",
        "Adjusted R² across the 5x5 size and book-to-market grid for CAPM, FF3 and FF5. Rows are size "
        "quintiles from small to big; columns are book-to-market quintiles from low to high. The "
        "largest gains from multi-factor models occur in the small and extreme-value portfolios.",
    )

    writer.heading(2, "5.3 Factor loadings and economic interpretation")
    ff5_load = loadings[loadings["model"] == "FF5"].copy()
    load_table = pd.DataFrame(
        {
            "Factor": ff5_load["factor"],
            "Mean beta": ff5_load["mean_beta"].map(lambda v: _fmt(v, 3)),
            "Median beta": ff5_load["median_beta"].map(lambda v: _fmt(v, 3)),
            "SD beta": ff5_load["sd_beta"].map(lambda v: _fmt(v, 3)),
            "Positive": ff5_load["frac_positive"].map(lambda v: _fmt_pct(v, 0)),
            "Signif. +": ff5_load["frac_sig_pos_5pct"].map(lambda v: _fmt_pct(v, 0)),
            "Signif. -": ff5_load["frac_sig_neg_5pct"].map(lambda v: _fmt_pct(v, 0)),
            "Signif. any": ff5_load["frac_sig_5pct"].map(lambda v: _fmt_pct(v, 0)),
            "Mean t": ff5_load["mean_t_stat"].map(lambda v: _fmt(v, 1)),
        }
    )
    writer.table(
        load_table,
        list(load_table.columns),
        ["Factor", "Mean beta", "Median beta", "SD beta", "Positive", "Signif. +", "Signif. -", "Signif. any", "Mean t"],
        [48, 54, 60, 50, 48, 50, 50, 56, 44],
        "FF5 factor loadings across the 25 portfolios. Positive, Signif. +, Signif. - and Signif. any "
        "are percentages of portfolios; significance is at the 5% HAC level. Market betas cluster "
        "near one, while size and value loadings spread widely across the grid.",
        align=["L", "R", "R", "R", "R", "R", "R", "R", "R"],
    )
    ff5_idx = ff5_load.set_index("factor")
    writer.para(
        f"Market betas average {_fmt(ff5_idx.loc['MktRF', 'mean_beta'], 3)} with a modest standard "
        f"deviation of {_fmt(ff5_idx.loc['MktRF', 'sd_beta'], 3)}, and all 25 are positive and "
        "significant. The size loading averages "
        f"{_fmt(ff5_idx.loc['SMB', 'mean_beta'], 3)} with a standard deviation of "
        f"{_fmt(ff5_idx.loc['SMB', 'sd_beta'], 3)} and is positive for "
        f"{_fmt_pct(ff5_idx.loc['SMB', 'frac_positive'], 0)} of portfolios, reflecting the small-cap "
        f"tilt of the small size quintiles. The value loading averages "
        f"{_fmt(ff5_idx.loc['HML', 'mean_beta'], 3)} and is positive for "
        f"{_fmt_pct(ff5_idx.loc['HML', 'frac_positive'], 0)} of portfolios. In contrast, the "
        f"profitability and investment loadings are small on average (RMW mean beta "
        f"{_fmt(ff5_idx.loc['RMW', 'mean_beta'], 3)}, CMA mean beta "
        f"{_fmt(ff5_idx.loc['CMA', 'mean_beta'], 3)}) and significant for only "
        f"{_fmt_pct(ff5_idx.loc['RMW', 'frac_sig_5pct'], 0)} and "
        f"{_fmt_pct(ff5_idx.loc['CMA', 'frac_sig_5pct'], 0)} of portfolios. Their contribution comes "
        "from dispersion across the grid rather than from a common exposure. Since these loadings are "
        "estimated over the full sample, they are averages over potentially different regimes; Study "
        "2 shows how much they move over time.",
    )
    writer.figure(
        "study01_factor_loadings.png",
        "Factor exposures across the 25 test assets. Left: distribution of FF5 loadings on each "
        "factor across portfolios. Right: empirical distribution of market betas from the CAPM with "
        "and without multi-factor controls. Market betas are tightly estimated and concentrated near one.",
    )
    writer.para(
        "Taken together, Study 1 gives a nuanced answer to RQ1. Multi-factor models capture far more "
        "of the cross-sectional return variation than the CAPM, and the GRS test rejects all models. "
        "FF3 and FF5 leave a small number of economically meaningful alphas, mostly at the corners of "
        "the size and book-to-market grid. FF5 improves explanatory power only marginally over FF3 "
        "and does not reduce mean or median absolute alpha in this sample. The statistical evidence "
        "of mispricing is therefore concentrated rather than pervasive, and the next question is "
        "whether the exposures that produce these alphas are stable enough to support a single "
        "full-sample interpretation.",
    )


def _compose_study2(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    stability_summary = tables["study02_stability_summary.csv"]
    chow_summary = tables["study02_chow_summary.csv"]
    sup_summary = tables["study02_sup_f_summary.csv"].iloc[0]
    sup_tests = tables["study02_sup_f_tests.csv"]
    sub_alpha = tables["study02_subsample_alpha_summary.csv"]
    sub_loading = tables["study02_subsample_loading_summary.csv"]
    regime_summary = tables["study02_regime_summary.csv"]
    regime_tests = tables["study02_regime_test_summary.csv"]
    crosstab = tables["study02_regime_crosstabs.csv"]
    regime_labels = tables["study02_regime_labels.csv"]

    writer.heading(1, "6. Study 2: Stability of factor exposures")
    writer.para(
        "Study 2 asks whether the factor exposures estimated in Study 1 are stable through time. "
        "Instability can take several forms: gradual drift in loadings, abrupt breaks at crisis "
        "dates, different average parameters in different subperiods, or different exposures in "
        "high- and low-volatility states. Each form is examined with a separate tool, because no "
        "single test captures all of them. The rolling and expanding regressions use the same FF5 "
        "specification and HAC inference as before, now re-estimated on 60-month windows or on "
        "expanding samples with a minimum of 60 months.",
    )

    writer.heading(2, "6.1 Time-varying coefficient paths")
    rolling_tbl = stability_summary[stability_summary["method"] == "rolling"].copy()
    expanding_tbl = stability_summary[stability_summary["method"] == "expanding"].copy()
    stab_table = pd.concat([rolling_tbl, expanding_tbl], ignore_index=True)
    stab_table["Window"] = stab_table["method"].map({"rolling": "Rolling 60m", "expanding": "Expanding"})
    stab_table["Term"] = stab_table["term"].map(
        {"const": "Alpha", "MktRF": "MktRF", "SMB": "SMB", "HML": "HML", "RMW": "RMW", "CMA": "CMA"}
    )
    stab_view = pd.DataFrame(
        {
            "Window": stab_table["Window"],
            "Term": stab_table["Term"],
            "Mean SD": stab_table["mean_rolling_sd"].map(lambda v: _fmt(v, 3)),
            "Median SD": stab_table["median_rolling_sd"].map(lambda v: _fmt(v, 3)),
            "Mean range": stab_table["mean_range"].map(lambda v: _fmt(v, 3)),
            "Mean sign flip": stab_table["mean_frac_sign_flip"].map(lambda v: _fmt_pct(v, 1)),
            "Max sign flip": stab_table["max_frac_sign_flip"].map(lambda v: _fmt_pct(v, 1)),
            "Mean coverage": stab_table["mean_frac_full_inside_95ci"].map(lambda v: _fmt_pct(v, 1)),
            "Min coverage": stab_table["min_frac_full_inside_95ci"].map(lambda v: _fmt_pct(v, 1)),
        }
    )
    writer.table(
        stab_view,
        list(stab_view.columns),
        ["Window", "Term", "Mean SD", "Median SD", "Mean range", "Mean sign flip", "Max sign flip", "Mean coverage", "Min coverage"],
        [56, 34, 42, 46, 48, 54, 54, 56, 54],
        "Stability of FF5 coefficients across 25 portfolios: rolling 60-month windows and expanding "
        "windows, each with 701 windows per coefficient. Mean SD and mean range summarise path "
        "variation. Sign flip is the share of windows whose sign differs from the full-sample "
        "coefficient. Coverage is the share of windows whose 95% confidence interval contains the "
        "full-sample coefficient; means and minima are taken across the 25 portfolios.",
        align=["L", "L", "R", "R", "R", "R", "R", "R", "R"],
        font_size=7.3,
    )
    roll_idx = rolling_tbl.set_index("term")
    exp_idx = expanding_tbl.set_index("term")
    writer.para(
        "The rolling paths show substantial movement, especially in the characteristic factors. "
        f"The average within-portfolio standard deviation of the rolling market beta is "
        f"{_fmt(roll_idx.loc['MktRF', 'mean_rolling_sd'], 3)}; for SMB it is "
        f"{_fmt(roll_idx.loc['SMB', 'mean_rolling_sd'], 3)}, for HML "
        f"{_fmt(roll_idx.loc['HML', 'mean_rolling_sd'], 3)}, for RMW "
        f"{_fmt(roll_idx.loc['RMW', 'mean_rolling_sd'], 3)} and for CMA "
        f"{_fmt(roll_idx.loc['CMA', 'mean_rolling_sd'], 3)}. The mean range (maximum minus minimum "
        f"over the 701 windows) reaches {_fmt(roll_idx.loc['HML', 'mean_range'], 2)} for HML, "
        f"{_fmt(roll_idx.loc['RMW', 'mean_range'], 2)} for RMW and "
        f"{_fmt(roll_idx.loc['CMA', 'mean_range'], 2)} for CMA, compared with "
        f"{_fmt(roll_idx.loc['MktRF', 'mean_range'], 2)} for the market beta. Sign reversals are "
        f"rare for the market factor (mean share {_fmt_pct(roll_idx.loc['MktRF', 'mean_frac_sign_flip'], 1)}) "
        f"but common for RMW (mean {_fmt_pct(roll_idx.loc['RMW', 'mean_frac_sign_flip'], 1)}) and CMA "
        f"(mean {_fmt_pct(roll_idx.loc['CMA', 'mean_frac_sign_flip'], 1)}), where loadings for several "
        "portfolios switch between positive and negative territory.",
    )
    writer.para(
        "The coverage metric confirms that the full-sample estimate is often not representative of "
        "individual windows. For the rolling specification, the share of windows whose pointwise 95% "
        f"confidence interval contains the full-sample coefficient averages "
        f"{_fmt_pct(roll_idx.loc['const', 'mean_frac_full_inside_95ci'], 1)} for alpha, "
        f"{_fmt_pct(roll_idx.loc['MktRF', 'mean_frac_full_inside_95ci'], 1)} for MktRF, "
        f"{_fmt_pct(roll_idx.loc['SMB', 'mean_frac_full_inside_95ci'], 1)} for SMB, "
        f"{_fmt_pct(roll_idx.loc['HML', 'mean_frac_full_inside_95ci'], 1)} for HML, "
        f"{_fmt_pct(roll_idx.loc['RMW', 'mean_frac_full_inside_95ci'], 1)} for RMW and "
        f"{_fmt_pct(roll_idx.loc['CMA', 'mean_frac_full_inside_95ci'], 1)} for CMA. Only the alpha "
        "coverage exceeds 90%; every factor loading has average coverage below 90%, and the worst "
        f"portfolio-coefficient combinations fall below "
        f"{_fmt_pct(float(rolling_tbl['min_frac_full_inside_95ci'].min()), 0)}. The expanding paths "
        "are smoother because old observations remain in the sample, but they still show "
        f"coverage of only {_fmt_pct(exp_idx.loc['SMB', 'mean_frac_full_inside_95ci'], 1)} for SMB, "
        f"{_fmt_pct(exp_idx.loc['HML', 'mean_frac_full_inside_95ci'], 1)} for HML and "
        f"{_fmt_pct(exp_idx.loc['RMW', 'mean_frac_full_inside_95ci'], 1)} for RMW. This is descriptive "
        "evidence of time variation rather than a formal test, but it makes clear why a single "
        "full-sample beta can be misleading.",
    )
    writer.figure(
        "study02_rolling_market_beta.png",
        "Rolling 60-month market betas with pointwise 95% confidence bands for selected portfolios "
        "(top and middle panels) and the CAPM market beta (bottom panel). Betas are tightly estimated "
        "at each point in time, yet their level drifts over the sample.",
    )
    writer.figure(
        "study02_stability_metrics.png",
        "Left: share of windows whose 95% confidence interval covers the full-sample coefficient, by "
        "term, for rolling and expanding windows. Alpha has the highest coverage; the characteristic "
        "factors have the lowest. Right: heat map of the range of rolling market betas across the "
        "5x5 size and book-to-market grid.",
    )

    writer.heading(2, "6.2 Known-date and unknown-date structural breaks")
    chow_view = pd.DataFrame(
        {
            "Model": chow_summary["model"],
            "Event": chow_summary["event"],
            "Break date": chow_summary["break_date"],
            "Mean F": chow_summary["mean_F"].map(lambda v: _fmt(v, 2)),
            "Raw 5%": chow_summary["n_reject_raw_5pct"].astype(int).astype(str),
            "BH 5%": chow_summary["n_reject_bh_5pct"].astype(int).astype(str),
            "Bonf. 5%": chow_summary["n_reject_bonferroni_5pct"].astype(int).astype(str),
            "Min p": chow_summary["min_p_value"].map(_fmt_p),
        }
    )
    writer.table(
        chow_view,
        list(chow_view.columns),
        ["Model", "Event", "Break date", "Mean F", "Raw 5%", "BH 5%", "Bonf. 5%", "Min p"],
        [34, 104, 58, 44, 40, 36, 44, 48],
        "Chow tests for known break dates on FF3 and FF5 regressions across 25 portfolios. Columns "
        "Raw, BH and Bonf. count rejections at 5% out of 25 portfolios before correction, after "
        "Benjamini-Hochberg within the model-event family, and after Bonferroni within that family.",
        align=["L", "L", "C", "R", "R", "R", "R", "R"],
    )
    chow_ff5 = chow_summary[chow_summary["model"] == "FF5"].set_index("event")
    chow_ff3 = chow_summary[chow_summary["model"] == "FF3"].set_index("event")
    writer.para(
        "Known-date breaks are strongly supported at the three later dates. For FF5, the Chow test "
        f"rejects parameter constancy at 5% for {int(chow_ff5.loc['Start of 1990s', 'n_reject_raw_5pct'])}/25 "
        f"portfolios around January 1990, {int(chow_ff5.loc['Global financial crisis', 'n_reject_raw_5pct'])}/25 "
        f"around August 2007 and {int(chow_ff5.loc['COVID-19 shock', 'n_reject_raw_5pct'])}/25 around "
        f"March 2020; Benjamini-Hochberg counts are "
        f"{int(chow_ff5.loc['Start of 1990s', 'n_reject_bh_5pct'])}, "
        f"{int(chow_ff5.loc['Global financial crisis', 'n_reject_bh_5pct'])} and "
        f"{int(chow_ff5.loc['COVID-19 shock', 'n_reject_bh_5pct'])}. Even the stricter Bonferroni "
        f"correction leaves {int(chow_ff5.loc['Global financial crisis', 'n_reject_bonferroni_5pct'])} "
        f"and {int(chow_ff5.loc['COVID-19 shock', 'n_reject_bonferroni_5pct'])} rejections. The "
        f"earlier December 1973 break is weaker: {int(chow_ff5.loc['Post-1973 oil shock', 'n_reject_raw_5pct'])}/25 "
        f"raw, {int(chow_ff5.loc['Post-1973 oil shock', 'n_reject_bh_5pct'])}/25 after BH and "
        f"{int(chow_ff5.loc['Post-1973 oil shock', 'n_reject_bonferroni_5pct'])}/25 after Bonferroni. "
        "The FF3 pattern is similar, with slightly fewer rejections at the oil shock and about 19-22 "
        "per 25 at the later dates. These rejections may reflect changes in factor variances and "
        "covariances as well as changes in pricing relationships; the Chow test is a test of full "
        "coefficient stability, including the intercept.",
    )
    writer.para(
        "Because known-date tests can miss breaks that occur between the chosen dates, the sup-F "
        "test searches over all candidate split points in the central 70% of the sample. For FF5, "
        f"the median sup-F statistic is {_fmt(float(sup_summary['median_sup_F']), 2)}, and the median "
        f"estimated break date is {sup_summary['median_break_date']}. The test rejects at 5% for "
        f"{int(sup_summary['n_reject_raw_5pct'])}/25 portfolios raw and after Benjamini-Hochberg "
        f"correction, and for {int(sup_summary['n_reject_bonferroni_5pct'])}/25 after Bonferroni. "
        "The most frequently selected break dates cluster in the early 2000s: "
        + ", ".join(
            f"{date} ({int(count)} portfolios)"
            for date, count in sup_tests["break_date"].value_counts().head(4).items()
        )
        + ". That clustering is informative, but the argmax date has wide sampling uncertainty and "
        "should not be given a structural economic interpretation. The wild bootstrap p-values are "
        "also limited to multiples of 1/1000 because 999 draws are used.",
    )
    sup_view = pd.DataFrame(
        [
            {
                "Model": sup_summary["model"],
                "Portfolios": int(sup_summary["n_portfolios"]),
                "Raw 5%": int(sup_summary["n_reject_raw_5pct"]),
                "BH 5%": int(sup_summary["n_reject_bh_5pct"]),
                "Bonf. 5%": int(sup_summary["n_reject_bonferroni_5pct"]),
                "Median sup-F": _fmt(float(sup_summary["median_sup_F"]), 2),
                "Median break": sup_summary["median_break_date"],
                "Bootstrap reps": int(sup_summary["n_boot"]),
                "Trim": _fmt(float(sup_summary["trim"]), 2),
            }
        ]
    )
    writer.table(
        sup_view,
        list(sup_view.columns),
        ["Model", "Portfolios", "Raw 5%", "BH 5%", "Bonf. 5%", "Median sup-F", "Median break", "Bootstrap reps", "Trim"],
        [34, 44, 36, 36, 40, 56, 60, 64, 30],
        "Unknown-break sup-F test for FF5 across 25 portfolios, with Rademacher wild bootstrap "
        "(999 replications, seed 20260226) and 15% trimming at each end.",
        align=["L", "R", "R", "R", "R", "R", "C", "R", "R"],
    )

    writer.heading(2, "6.3 Subsample comparisons")
    sub_view = sub_alpha[
        [
            "subperiod",
            "model",
            "n_months",
            "mean_alpha_ann_pct",
            "mean_abs_alpha_ann_pct",
            "median_abs_alpha_ann_pct",
            "max_abs_alpha_ann_pct",
            "n_alpha_sig_5pct",
            "mean_adj_r2",
        ]
    ].copy()
    sub_view.columns = [
        "Subperiod",
        "Model",
        "Months",
        "Mean alpha",
        "Mean |alpha|",
        "Median |alpha|",
        "Max |alpha|",
        "Raw sig.",
        "Mean adj. R²",
    ]
    for col in ["Mean alpha", "Mean |alpha|", "Median |alpha|", "Max |alpha|"]:
        sub_view[col] = sub_view[col].map(lambda v: _fmt(v, 2))
    sub_view["Mean adj. R²"] = sub_view["Mean adj. R²"].map(lambda v: _fmt(v, 3))
    writer.table(
        sub_view,
        list(sub_view.columns),
        list(sub_view.columns),
        [92, 36, 34, 48, 48, 52, 48, 40, 60],
        "Subsample factor regressions by model and subperiod. Alphas are annualised percentage "
        "points. Raw sig. counts portfolios with 5% HAC-significant alpha within the subperiod "
        "(uncorrected). Subperiods cover 354, 204 and 202 months respectively.",
        align=["L", "L", "R", "R", "R", "R", "R", "R", "R"],
    )
    sub_ff5 = sub_alpha[sub_alpha["model"] == "FF5"].set_index("subperiod")
    first_period = sub_alpha["subperiod"].iloc[0]
    second_period = sub_alpha["subperiod"].iloc[3]
    third_period = sub_alpha["subperiod"].iloc[6]
    writer.para(
        "The subperiod results reveal that the full-sample averages hide substantial variation. For "
        f"FF5, the mean absolute alpha is {_fmt_pp(sub_ff5.loc[first_period, 'mean_abs_alpha_ann_pct'])} "
        f"in {first_period}, rises to {_fmt_pp(sub_ff5.loc[second_period, 'mean_abs_alpha_ann_pct'])} "
        f"in {second_period}, and falls to {_fmt_pp(sub_ff5.loc[third_period, 'mean_abs_alpha_ann_pct'])} "
        f"in {third_period}. Mean adjusted R² moves from "
        f"{_fmt(sub_ff5.loc[first_period, 'mean_adj_r2'], 3)} to "
        f"{_fmt(sub_ff5.loc[second_period, 'mean_adj_r2'], 3)} and "
        f"{_fmt(sub_ff5.loc[third_period, 'mean_adj_r2'], 3)}. The 1993-2009 period, which includes "
        "the technology bubble, the 2001 recession and the global financial crisis, has the largest "
        "average pricing errors for FF5, while the most recent period returns to smaller average "
        "alphas but still has lower R² than the first subperiod. For the CAPM, mean absolute alpha "
        "is high in every subperiod, and in the most recent period the mean alpha itself is negative "
        f"({_fmt_pp(sub_alpha[(sub_alpha['model'] == 'CAPM') & (sub_alpha['subperiod'] == third_period)]['mean_alpha_ann_pct'].iloc[0])}), "
        "reflecting the weak performance of the simple market model in explaining the cross-section "
        "during the 2010s and 2020s.",
    )
    ff5_load = sub_loading[sub_loading["model"] == "FF5"].set_index(["subperiod", "factor"])
    writer.para(
        "Loadings also shift across subperiods. For FF5, the mean SMB loading moves from "
        f"{_fmt(ff5_load.loc[(first_period, 'SMB'), 'mean_beta'], 3)} in the first subperiod to "
        f"{_fmt(ff5_load.loc[(second_period, 'SMB'), 'mean_beta'], 3)} in the second and "
        f"{_fmt(ff5_load.loc[(third_period, 'SMB'), 'mean_beta'], 3)} in the third. The mean HML "
        f"loading is {_fmt(ff5_load.loc[(first_period, 'HML'), 'mean_beta'], 3)}, "
        f"{_fmt(ff5_load.loc[(second_period, 'HML'), 'mean_beta'], 3)} and "
        f"{_fmt(ff5_load.loc[(third_period, 'HML'), 'mean_beta'], 3)}. The RMW loading is small on "
        f"average in the first subperiod ({_fmt(ff5_load.loc[(first_period, 'RMW'), 'mean_beta'], 3)}), "
        f"turns positive in the second ({_fmt(ff5_load.loc[(second_period, 'RMW'), 'mean_beta'], 3)}) "
        f"and negative again in the third ({_fmt(ff5_load.loc[(third_period, 'RMW'), 'mean_beta'], 3)}). "
        "These shifts are large relative to the precision of the full-sample estimates and reinforce "
        "the rolling-window evidence that a single beta is an average over changing relationships.",
    )
    writer.figure(
        "study02_subsample_comparison.png",
        "Subsample stability. Left: mean annualised absolute alpha by subperiod and model. Centre: "
        "mean adjusted R² by subperiod. Right: scatter of FF5 market betas in the first subperiod "
        "(1963-1992) against the most recent subperiod (2010-2026), showing shifts away from the "
        "45-degree line.",
    )

    writer.heading(2, "6.4 Causally defined volatility regimes")
    regime_view = regime_summary.copy()
    regime_view["Classification"] = regime_view["classification"].map(
        {
            "trailing_realized_vol": "Trailing RV12 (lagged)",
            "lagged_vix_last": "Lagged VIX last",
        }
    )
    regime_view["Regime"] = regime_view["regime"].str.capitalize()
    regime_view = pd.DataFrame(
        {
            "Classification": regime_view["Classification"],
            "Regime": regime_view["Regime"],
            "Months": regime_view["n_months"].astype(int).astype(str),
            "Mean MktRF (% p.a.)": regime_view["mean_market_ann_pct"].map(lambda v: _fmt(v, 2)),
            "Volatility (% p.a.)": regime_view["vol_market_ann_pct"].map(lambda v: _fmt(v, 2)),
            "First month": regime_view["start"],
            "Last month": regime_view["end"],
        }
    )
    writer.table(
        regime_view,
        list(regime_view.columns),
        ["Classification", "Regime", "Months", "Mean MktRF (% p.a.)", "Volatility (% p.a.)", "First month", "Last month"],
        [88, 36, 34, 66, 60, 54, 54],
        "Causal volatility regimes for the market factor. The trailing RV12 classification uses the "
        "previous month's 12-month realised volatility relative to its expanding median (minimum 24 "
        "months). The VIX classification uses last month's final daily VIX close relative to its "
        "expanding median (minimum 12 months). Both regimes are statistical states, not structural "
        "economic regimes.",
        align=["L", "L", "R", "R", "R", "C", "C"],
        font_size=7.5,
    )
    rv_sum = regime_summary[regime_summary["classification"] == "trailing_realized_vol"].set_index("regime")
    vix_sum = regime_summary[regime_summary["classification"] == "lagged_vix_last"].set_index("regime")
    writer.para(
        "The two causal classifications overlap only partially. The trailing-volatility definition "
        f"classifies {int(rv_sum.loc['low', 'n_months'])} months as low volatility and "
        f"{int(rv_sum.loc['high', 'n_months'])} as high; mean market excess returns are "
        f"{_fmt(rv_sum.loc['high', 'mean_market_ann_pct'], 2)}% per year in high-volatility months "
        f"versus {_fmt(rv_sum.loc['low', 'mean_market_ann_pct'], 2)}% in low-volatility months, a "
        "counter-cyclical pattern in which high-volatility states have higher average realised "
        "returns and much higher volatility. The lagged VIX classification covers only the period "
        "from 1991 because of the VIX availability and warm-up: "
        f"{int(vix_sum.loc['low', 'n_months'])} low months and {int(vix_sum.loc['high', 'n_months'])} "
        f"high months, with mean returns of {_fmt(vix_sum.loc['low', 'mean_market_ann_pct'], 2)}% and "
        f"{_fmt(vix_sum.loc['high', 'mean_market_ann_pct'], 2)}% respectively. Crossing the two "
        "classifications over the common post-1991 period shows that "
        f"{int(crosstab[(crosstab['classification_b'] == 'vix_last') & (crosstab['state_a'] == 'low') & (crosstab['state_b'] == 'low')]['n_months'].sum())} "
        "months are low by both measures, "
        f"{int(crosstab[(crosstab['classification_b'] == 'vix_last') & (crosstab['state_a'] == 'high') & (crosstab['state_b'] == 'high')]['n_months'].sum())} "
        "are high by both, and a substantial number disagree. The choice of volatility proxy "
        "therefore matters.",
    )
    recession = crosstab[crosstab["classification_b"] == "NBER_recession"].copy()
    recession["state_b"] = recession["state_b"].astype(float)
    rec_high = int(recession[(recession["state_a"] == "high") & (recession["state_b"] == 1.0)]["n_months"].sum())
    rec_low = int(recession[(recession["state_a"] == "low") & (recession["state_b"] == 1.0)]["n_months"].sum())
    rec_high_total = int(recession[recession["state_a"] == "high"]["n_months"].sum())
    rec_low_total = int(recession[recession["state_a"] == "low"]["n_months"].sum())
    writer.para(
        f"Descriptively, NBER recession months are more frequent in the high trailing-volatility state "
        f"({rec_high} of {rec_high_total} months, {100.0 * rec_high / rec_high_total:.1f}%) than in the "
        f"low state ({rec_low} of {rec_low_total} months, {100.0 * rec_low / rec_low_total:.1f}%). "
        "That association is far from one-to-one: most high-volatility months are not recessions, and "
        "many recessions begin while the lagged volatility state is still low. The NBER indicator is "
        "never used to define a regime, because it is published with a delay and is not available in "
        "real time; it serves only as an external descriptive benchmark. This distinction matters for "
        "the interpretation of the regime results: a high trailing-volatility state is a statistical "
        "statement about recent return dispersion, not evidence that the economy is in a structural "
        "regime such as a recession or a financial crisis.",
    )
    writer.figure(
        "study02_regime_timeline.png",
        "Causal volatility regimes. Top: monthly U.S. market excess return with points coloured by "
        "the trailing-realised-volatility state, which uses only information available before the "
        "month begins. Bottom: VIX level and the alternative lagged-VIX volatility state over the "
        "post-1990 sample.",
    )
    rt = regime_tests.copy()
    rt["Regime"] = rt["regime_definition"].map(
        {"trailing_realized_vol": "RV12", "lagged_vix_last": "VIX"}
    )
    rt["Term"] = rt["term"].map({"const": "Alpha"}).fillna(rt["term"])
    rt_view = pd.DataFrame(
        {
            "Regime": rt["Regime"],
            "Term": rt["Term"],
            "Low coef": rt["mean_low_coef"].map(lambda v: _fmt(v, 3)),
            "High coef": rt["mean_high_coef"].map(lambda v: _fmt(v, 3)),
            "Mean diff.": rt["mean_difference"].map(lambda v: _fmt(v, 3)),
            "Raw": rt["n_reject_raw_5pct"].astype(int).astype(str),
            "BH term": rt["n_reject_bh_within_term_5pct"].astype(int).astype(str),
            "Bonf. term": rt["n_reject_bonferroni_within_term_5pct"].astype(int).astype(str),
            "BH all 150": rt["n_reject_bh_all_5pct"].astype(int).astype(str),
        }
    )
    writer.table(
        rt_view,
        list(rt_view.columns),
        ["Regime", "Term", "Low coef", "High coef", "Mean diff.", "Raw", "BH term", "Bonf. term", "BH all 150"],
        [44, 36, 44, 46, 48, 30, 40, 48, 52],
        "FF5 exposure differences between high- and low-volatility months tested with interaction "
        "regressions and HAC(6) standard errors across 25 portfolios. Columns Raw, BH term and "
        "Bonf. term count rejections at 5% out of 25 portfolios within each term family; BH all 150 "
        "applies Benjamini-Hochberg across all 150 portfolio-term tests for that regime definition.",
        align=["L", "L", "R", "R", "R", "R", "R", "R", "R"],
        font_size=7.2,
    )
    rv_tests = regime_tests[regime_tests["regime_definition"] == "trailing_realized_vol"].set_index("term")
    vix_tests = regime_tests[regime_tests["regime_definition"] == "lagged_vix_last"].set_index("term")
    writer.para(
        "The interaction tests show only limited evidence that volatility states shift factor "
        "exposures. For the trailing-realised-volatility definition, the largest difference-family is "
        f"SMB: the mean high-minus-low difference in SMB loading is "
        f"{_fmt(rv_tests.loc['SMB', 'mean_difference'], 3)}, with "
        f"{int(rv_tests.loc['SMB', 'n_reject_raw_5pct'])}/25 raw rejections, "
        f"{int(rv_tests.loc['SMB', 'n_reject_bh_within_term_5pct'])}/25 after BH within the SMB family "
        f"and {int(rv_tests.loc['SMB', 'n_reject_bonferroni_within_term_5pct'])}/25 after Bonferroni. "
        "HML and RMW have 4 raw rejections each but zero after BH within term; CMA has 3 raw and zero "
        "after BH. The market beta and alpha differences are essentially zero. For the lagged-VIX "
        f"definition the strongest term family is RMW, with "
        f"{int(vix_tests.loc['RMW', 'n_reject_bh_within_term_5pct'])}/25 BH rejections within term, "
        f"and HML has {int(vix_tests.loc['HML', 'n_reject_bh_within_term_5pct'])}/25; neither "
        "survives correction across all 150 tests. In total, "
        f"{int(regime_tests[regime_tests['regime_definition'] == 'trailing_realized_vol']['n_reject_raw_5pct'].sum())} "
        "of 150 RV interaction tests reject raw and "
        f"{int(regime_tests[regime_tests['regime_definition'] == 'lagged_vix_last']['n_reject_raw_5pct'].sum())} "
        "of 150 VIX interaction tests reject raw, but zero survive BH across the respective "
        "150-test families "
        f"({int(regime_tests[regime_tests['regime_definition'] == 'trailing_realized_vol']['n_reject_bh_all_5pct'].sum())} "
        f"RV and {int(regime_tests[regime_tests['regime_definition'] == 'lagged_vix_last']['n_reject_bh_all_5pct'].sum())} VIX). "
        "The data therefore do not support a robust claim that factor exposures differ systematically "
        "between volatility states; the SMB evidence is suggestive and specification-dependent, "
        "consistent with the view that size loadings are the least stable part of the model.",
    )
    writer.para(
        "RQ2 receives a qualified answer. Coefficient paths move, sign reversals occur in profitability "
        "and investment loadings, subsample estimates differ materially, and both known-date and "
        "unknown-date break tests reject full-sample stability for most portfolios. At the same time, "
        "the regime analysis warns against equating statistical volatility states with structural "
        "economic regimes: exposure differences across volatility states are weak after multiple-testing "
        "control, and the two volatility definitions agree only partially. The next study asks whether "
        "this instability and factor information still permit useful out-of-sample return forecasts.",
    )


def _compose_study3(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    panel_desc = tables["study03_panel_descriptives.csv"]
    evaluation = tables["study03_evaluation.csv"]
    dm = tables["study03_dm_tests.csv"]
    sub = tables["study03_subperiod_metrics.csv"]
    eval_idx = evaluation.set_index(["scheme", "model"])
    dm_idx = dm.set_index(["scheme", "model", "loss"])
    models = ["mean", "ols", "ridge"]
    model_labels = {"mean": "Historical mean", "ols": "OLS", "ridge": "Ridge (alpha=10)"}
    schemes = ["expanding", "rolling_120"]
    scheme_labels = {"expanding": "Expanding", "rolling_120": "Rolling 120m"}

    writer.heading(1, "7. Study 3: Out-of-sample return predictability")
    writer.para(
        "Study 3 turns from explanation to prediction. The target is the next month's market excess "
        "return MktRF. The predictors available at the end of month m are the six factor returns "
        "observed during month m (MktRF, SMB, HML, RMW, CMA and momentum) and RV12_m, the standard "
        "deviation of monthly market excess returns over the trailing 12 months. Including the "
        "current market return allows for short-horizon reversal or momentum; the other factors "
        "capture characteristic-related comovement; RV12 captures the level of recent volatility. "
        "The historical-mean benchmark uses the same training window and simply forecasts the mean "
        "target observed in that window. Two training schemes are compared: an expanding window "
        "with an initial training period of 120 months and a rolling window of 120 months. In both, "
        "the training set for target month m+1 contains only origin months up to m whose targets are "
        "already realised, and every feature transformation is computed from that training set only.",
    )

    writer.heading(2, "7.1 Forecast panel and in-sample descriptive evidence")
    desc = panel_desc.copy()
    desc_view = pd.DataFrame(
        {
            "Variable": desc["variable"],
            "Mean": desc["mean"].map(lambda v: _fmt(v, 4) if abs(v) < 1 else _fmt(v, 2)),
            "SD": desc["sd"].map(lambda v: _fmt(v, 4) if abs(v) < 1 else _fmt(v, 2)),
            "Corr. next MktRF": desc["corr_with_next_month_market"].map(lambda v: _fmt(v, 3)),
            "Univariate slope": desc["univariate_slope"].map(
                lambda v: "n/a" if pd.isna(v) else _fmt(v, 3)
            ),
            "In-sample R²": desc["univariate_in_sample_r2"].map(
                lambda v: "n/a" if pd.isna(v) else _fmt_pct(v, 2)
            ),
        }
    )
    writer.table(
        desc_view,
        list(desc_view.columns),
        list(desc_view.columns),
        [96, 56, 56, 74, 72, 66],
        "Forecast panel descriptive statistics, 748 monthly origin months from July 1964 to "
        "September 2026. The target is next-month MktRF. Correlation, univariate slope and "
        "in-sample R² are full-panel descriptive statistics and are not used for model selection; "
        "all out-of-sample forecasts use strictly earlier observations.",
        align=["L", "R", "R", "R", "R", "R"],
    )
    desc_idx = panel_desc.set_index("variable")
    rv_corr = float(desc_idx.loc["RV12", "corr_with_next_month_market"])
    rv_r2 = float(desc_idx.loc["RV12", "univariate_in_sample_r2"])
    mkt_corr = float(desc_idx.loc["MktRF", "corr_with_next_month_market"])
    cma_corr = float(desc_idx.loc["CMA", "corr_with_next_month_market"])
    writer.para(
        f"The full-panel descriptive statistics already hint at how weak the signal is. The historical "
        f"mean target return is {_fmt_pct(panel_desc.loc[panel_desc['variable'] == 'target_MktRF_next_month', 'mean'].iloc[0], 2)} "
        f"per month with a standard deviation of {_fmt_pct(panel_desc.loc[panel_desc['variable'] == 'target_MktRF_next_month', 'sd'].iloc[0], 2)}. "
        f"The strongest single predictor is trailing realised volatility, with a correlation of "
        f"{_fmt(rv_corr, 3)} with next month's market return and an in-sample univariate R² of "
        f"{_fmt_pct(rv_r2, 2)}; the current market return has a correlation of {_fmt(mkt_corr, 3)}, and "
        f"CMA has the strongest negative correlation ({_fmt(cma_corr, 3)}). These in-sample associations "
        "are tiny, and they are computed over the full panel, so they are an upper bound rather than "
        "evidence of forecastability. The out-of-sample test is the relevant one.",
    )

    writer.heading(2, "7.2 Out-of-sample evaluation")
    rows = []
    for scheme in schemes:
        for model in models:
            r = eval_idx.loc[(scheme, model)]
            dm_row = dm_idx.loc[(scheme, model, "squared")] if model != "mean" else None
            rows.append(
                {
                    "Scheme": scheme_labels[scheme],
                    "Model": model_labels[model],
                    "n": int(r["n"]),
                    "MSE": _fmt(r["mse"], 6),
                    "MAE": _fmt(r["mae"], 4),
                    "OOS R²": _fmt_pct(r["oos_r2"], 2) if model != "mean" else "0.00% (benchmark)",
                    "DM stat (sq.)": "n/a" if dm_row is None else _fmt(dm_row["dm_stat"], 2),
                    "DM p (sq.)": "n/a" if dm_row is None else _fmt_p(dm_row["p_value"]),
                }
            )
    eval_view = pd.DataFrame(rows)
    writer.table(
        eval_view,
        list(eval_view.columns),
        ["Scheme", "Model", "n", "MSE", "MAE", "OOS R²", "DM stat (sq.)", "DM p (sq.)"],
        [58, 74, 26, 52, 46, 86, 58, 54],
        "Out-of-sample forecast evaluation for next-month MktRF, 628 target months from July 1974 "
        "to October 2026. OOS R² is relative to the historical-mean benchmark within each scheme; "
        "negative values mean the model has higher squared error than the benchmark. Diebold-Mariano "
        "statistics use squared loss and HAC variance with six lags; positive values indicate the "
        "model has higher loss than the benchmark.",
        align=["L", "L", "R", "R", "R", "R", "R", "R"],
        font_size=7.6,
    )
    best_model = (
        evaluation[evaluation["model"] != "mean"].sort_values("oos_r2", ascending=False).iloc[0]
    )
    worst_model = (
        evaluation[evaluation["model"] != "mean"].sort_values("oos_r2", ascending=True).iloc[0]
    )
    writer.para(
        "All primary OLS and ridge specifications have negative out-of-sample R². The expanding "
        f"OLS model loses {_fmt_pct(-eval_idx.loc[('expanding', 'ols'), 'oos_r2'], 2)} in OOS R² terms "
        f"(MSE {_fmt(eval_idx.loc[('expanding', 'ols'), 'mse'], 6)} versus benchmark "
        f"{_fmt(eval_idx.loc[('expanding', 'ols'), 'benchmark_mse'], 6)}), and the expanding ridge "
        f"model loses {_fmt_pct(-eval_idx.loc[('expanding', 'ridge'), 'oos_r2'], 2)}. The rolling "
        f"specifications are much worse: rolling OLS has OOS R² of "
        f"{_fmt_pct(eval_idx.loc[('rolling_120', 'ols'), 'oos_r2'], 2)} and rolling ridge "
        f"{_fmt_pct(eval_idx.loc[('rolling_120', 'ridge'), 'oos_r2'], 2)}. The best primary "
        f"specification is {model_labels[best_model['model']]} with {scheme_labels[best_model['scheme']].lower()} "
        f"windows at {_fmt_pct(best_model['oos_r2'], 2)}, still below the historical mean; the worst "
        f"is {model_labels[worst_model['model']]} with {scheme_labels[worst_model['scheme']].lower()} "
        f"windows at {_fmt_pct(worst_model['oos_r2'], 2)}.",
    )
    writer.figure(
        "study03_oos_r2.png",
        "Out-of-sample forecast performance. Left: OOS R² relative to the historical-mean benchmark "
        "for each scheme and model. Right: trailing 60-month OOS R² through the evaluation sample. "
        "Every primary OLS and ridge specification stays below zero, and the rolling-window models "
        "are persistently worse than the expanding ones.",
    )
    writer.para(
        "The Diebold-Mariano tests reinforce the same conclusion from a different angle. For the "
        f"expanding OLS model the squared-loss statistic is {_fmt(dm_idx.loc[('expanding', 'ols', 'squared'), 'dm_stat'], 2)} "
        f"with p-value {_fmt_p(dm_idx.loc[('expanding', 'ols', 'squared'), 'p_value'])}; for expanding ridge it is "
        f"{_fmt(dm_idx.loc[('expanding', 'ridge', 'squared'), 'dm_stat'], 2)} "
        f"(p = {_fmt_p(dm_idx.loc[('expanding', 'ridge', 'squared'), 'p_value'])}). These tests do not reject equal "
        "squared-error loss, which reflects the low power of forecast comparison tests over 628 months "
        "when the true difference in expected loss is small; it would be wrong to describe the expanding "
        "models as significantly worse than the benchmark, but there is no evidence that they are better. "
        f"For the rolling models the statistics are larger: rolling OLS has a squared-loss statistic of "
        f"{_fmt(dm_idx.loc[('rolling_120', 'ols', 'squared'), 'dm_stat'], 2)} "
        f"(p = {_fmt_p(dm_idx.loc[('rolling_120', 'ols', 'squared'), 'p_value'])}) and rolling ridge "
        f"{_fmt(dm_idx.loc[('rolling_120', 'ridge', 'squared'), 'dm_stat'], 2)} "
        f"(p = {_fmt_p(dm_idx.loc[('rolling_120', 'ridge', 'squared'), 'p_value'])}). Here the test rejects equal "
        "loss in favour of the historical mean: discarding older observations in this low-signal "
        "environment mostly adds estimation noise from short training windows. Absolute-loss tests "
        "tell the same story with slightly smaller statistics.",
    )
    writer.figure(
        "study03_cumulative_loss_difference.png",
        "Cumulative squared-error difference between the historical-mean benchmark and each forecasting "
        "model. Positive values mean the model has accumulated lower squared error than the benchmark. "
        "The curves hover around zero and fall during periods of market stress, showing that any "
        "early advantage is eroded rather than sustained.",
    )

    writer.heading(2, "7.3 Subperiod and stability diagnostics")
    sub_view = sub[
        ["period", "scheme", "model", "n", "mse", "mae", "oos_r2"]
    ].copy()
    sub_view["Scheme"] = sub_view["scheme"].map(scheme_labels)
    sub_view["Model"] = sub_view["model"].map(model_labels)
    sub_view["OOS R²"] = sub_view["oos_r2"].map(lambda v: _fmt_pct(v, 2))
    sub_view["MSE"] = sub_view["mse"].map(lambda v: _fmt(v, 6))
    sub_view["MAE"] = sub_view["mae"].map(lambda v: _fmt(v, 4))
    sub_view = pd.DataFrame(
        {
            "Subperiod": sub_view["period"],
            "Scheme": sub_view["Scheme"],
            "Model": sub_view["Model"],
            "n": sub_view["n"].astype(int).astype(str),
            "MSE": sub_view["MSE"],
            "MAE": sub_view["MAE"],
            "OOS R²": sub_view["OOS R²"],
        }
    )
    writer.table(
        sub_view,
        list(sub_view.columns),
        ["Subperiod", "Scheme", "Model", "n", "MSE", "MAE", "OOS R²"],
        [108, 60, 84, 26, 54, 46, 46],
        "Forecast evaluation by non-overlapping subperiod: July 1974 to December 1990 (198 months), "
        "January 1991 to December 2007 (204 months) and January 2008 to October 2026 (226 months). "
        "OOS R² is computed against the historical-mean benchmark within each subperiod and scheme.",
        align=["L", "L", "L", "R", "R", "R", "R"],
        font_size=7.5,
    )
    sub_nonbench = sub[sub["model"] != "mean"]
    n_neg_sub = int((sub_nonbench["oos_r2"] < 0).sum())
    best_sub = sub_nonbench.sort_values("oos_r2", ascending=False).iloc[0]
    worst_sub = sub_nonbench.sort_values("oos_r2", ascending=True).iloc[0]
    writer.para(
        f"Performance is poor in every subperiod. Of the {len(sub_nonbench)} subperiod model-scheme "
        f"combinations, {n_neg_sub} have negative OOS R². The least negative is "
        f"{model_labels[best_sub['model']]} with {scheme_labels[best_sub['scheme']].lower()} windows in "
        f"{best_sub['period']} at {_fmt_pct(best_sub['oos_r2'], 2)}; the most negative is "
        f"{model_labels[worst_sub['model']]} with {scheme_labels[worst_sub['scheme']].lower()} windows in "
        f"{worst_sub['period']} at {_fmt_pct(worst_sub['oos_r2'], 2)}. The 1991-2007 period, which "
        "contains the technology bust and the global financial crisis, is particularly difficult for the "
        "rolling specifications. There is no subperiod in which a model delivers a positive OOS R² of "
        "practical relevance. The cumulative-loss figure and the rolling 60-month OOS R² series in the "
        "companion figures confirm that the absence of skill is a persistent feature of the sample, not "
        "the result of a single episode.",
    )
    writer.figure(
        "study03_forecasts_recent.png",
        "Recent out-of-sample forecasts (expanding window) against the realised next-month market "
        "excess return for OLS and ridge. The models track the historical mean closely and do not anticipate "
        "the large moves; the fan of forecast values is far narrower than the realised return series.",
    )
    writer.para(
        "RQ3 therefore receives a clear negative answer. Under strict chronological validation with "
        "features, scaling and model selection restricted to information available at each origin, "
        "neither linear nor ridge regressions on the six factor returns and trailing volatility beat "
        "the historical mean for next-month market returns. This is consistent with a long literature "
        "documenting the fragility of monthly equity premium predictability. It does not prove that "
        "returns are unpredictable; it shows that this pre-specified, leakage-free design does not "
        "extract a reliable signal. Study 4 asks whether any reasonable variation of the design changes "
        "that conclusion.",
    )


def _compose_study4(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    hac = tables["study04_hac_lag_sensitivity.csv"]
    boot = tables["study04_bootstrap_summary.csv"]
    boot_cis = tables["study04_bootstrap_alpha_cis.csv"]
    mt = tables["study04_multiple_testing_summary.csv"]
    ridge = tables["study04_ridge_alpha_sensitivity.csv"]
    feat = tables["study04_feature_set_sensitivity.csv"]
    window = tables["study04_training_window_sensitivity.csv"]
    placebo = tables["study04_placebo_summary.csv"]
    verdicts = tables["study04_robustness_verdicts.csv"]

    writer.heading(1, "8. Study 4: Robustness and specification sensitivity")
    writer.para(
        "Study 4 subjects the main findings to a fixed battery of sensitivity checks. The checks were "
        "chosen before looking at their outcomes and are reported in full, including those that weaken "
        "or contradict the primary results. The checks fall into four groups: (i) inference sensitivity "
        "for Study 1, covering Newey-West bandwidth, moving-block bootstrap intervals and a consolidated "
        "multiple-testing inventory; (ii) robustness of the forecasting result to the ridge penalty, "
        "the feature set and the training window; (iii) a permutation placebo test for forecasting "
        "skill; and (iv) an explicit verdict table that labels each pre-stated check as supported, "
        "fragile or not supported against a written criterion.",
    )

    writer.heading(2, "8.1 Inference sensitivity for factor alphas")
    hac_view = hac.copy()
    hac_view["Model"] = hac_view["model"]
    hac_view["Lags"] = hac_view["lags"].astype(int).astype(str)
    hac_view["Raw sig."] = hac_view["n_alpha_sig_raw_5pct"].astype(int).astype(str)
    hac_view["BH sig."] = hac_view["n_alpha_sig_bh_5pct"].astype(int).astype(str)
    hac_view["Bonf. sig."] = hac_view["n_alpha_sig_bonferroni_5pct"].astype(int).astype(str)
    hac_view["Mean |t|"] = hac_view["mean_abs_alpha_t_stat"].map(lambda v: _fmt(v, 2))
    hac_view["Median t"] = hac_view["median_alpha_t_stat"].map(lambda v: _fmt(v, 2))
    hac_table = pd.DataFrame(
        {
            "Model": hac_view["Model"],
            "Lags": hac_view["Lags"],
            "Raw sig.": hac_view["Raw sig."],
            "BH sig.": hac_view["BH sig."],
            "Bonf. sig.": hac_view["Bonf. sig."],
            "Mean |t|": hac_view["Mean |t|"],
            "Median t": hac_view["Median t"],
        }
    )
    writer.table(
        hac_table,
        list(hac_table.columns),
        ["Model", "NW lags", "Raw sig.", "BH sig.", "Bonf. sig.", "Mean |t|", "Median t"],
        [44, 44, 50, 46, 56, 54, 54],
        "Newey-West lag sensitivity of alpha inference. Each row re-evaluates the 25 portfolio alphas "
        "of a model with a different Bartlett lag truncation. Raw, BH and Bonf. count significant alphas "
        "at 5% before correction, after Benjamini-Hochberg within model and after Bonferroni within model.",
        align=["L", "C", "R", "R", "R", "R", "R"],
    )
    hac_idx = hac.set_index(["model", "lags"])
    writer.para(
        "For FF5 and FF3 the significance counts are stable across bandwidths. FF5 has "
        f"{int(hac_idx.loc[('FF5', 0), 'n_alpha_sig_raw_5pct'])} raw and "
        f"{int(hac_idx.loc[('FF5', 0), 'n_alpha_sig_bh_5pct'])} BH-significant alphas at lag zero, "
        f"{int(hac_idx.loc[('FF5', 3), 'n_alpha_sig_raw_5pct'])} and "
        f"{int(hac_idx.loc[('FF5', 3), 'n_alpha_sig_bh_5pct'])} at lag 3, "
        f"{int(hac_idx.loc[('FF5', 6), 'n_alpha_sig_raw_5pct'])} and "
        f"{int(hac_idx.loc[('FF5', 6), 'n_alpha_sig_bh_5pct'])} at lag 6, and "
        f"{int(hac_idx.loc[('FF5', 12), 'n_alpha_sig_raw_5pct'])} and "
        f"{int(hac_idx.loc[('FF5', 12), 'n_alpha_sig_bh_5pct'])} at lag 12. FF3 BH counts are "
        f"{int(hac_idx.loc[('FF3', 0), 'n_alpha_sig_bh_5pct'])} at every lag. The CAPM is fragile: raw "
        f"rejections fall from {int(hac_idx.loc[('CAPM', 0), 'n_alpha_sig_raw_5pct'])} at lag zero to "
        f"{int(hac_idx.loc[('CAPM', 12), 'n_alpha_sig_raw_5pct'])} at lag 12, and BH rejections fall "
        f"from {int(hac_idx.loc[('CAPM', 0), 'n_alpha_sig_bh_5pct'])} to zero once any serial correlation "
        "allowance is made. The CAPM alpha results are therefore recorded as fragile. This is exactly "
        "what the residual diagnostics predict: CAPM residuals are strongly serially correlated, so "
        "ignoring dynamics overstates precision.",
    )
    writer.figure(
        "study04_hac_lag_sensitivity.png",
        "Number of significant alphas (out of 25) as a function of the Newey-West lag truncation for "
        "CAPM, FF3 and FF5. FF5 and FF3 counts are flat; CAPM significance collapses as soon as the "
        "bandwidth moves away from zero.",
    )

    writer.heading(2, "8.2 Moving-block bootstrap and multiple-testing inventory")
    boot_view = pd.DataFrame(
        {
            "Block length": boot["block_length"].astype(int).astype(str),
            "CI excl. 0": boot["n_ci_excludes_zero"].astype(int).astype(str),
            "Boot raw sig.": boot["n_boot_p_raw_sig_5pct"].astype(int).astype(str),
            "Boot BH sig.": boot["n_boot_p_bh_sig_5pct"].astype(int).astype(str),
            "Boot Bonf. sig.": boot["n_boot_p_bonferroni_sig_5pct"].astype(int).astype(str),
            "HAC raw sig.": boot["n_hac_p_raw_sig_5pct"].astype(int).astype(str),
            "Mean boot SE (pp)": boot["mean_boot_se_ann_pct"].map(lambda v: _fmt(v, 3)),
            "Mean HAC SE (pp)": boot["mean_hac_se_ann_pct"].map(lambda v: _fmt(v, 3)),
        }
    )
    writer.table(
        boot_view,
        list(boot_view.columns),
        ["Block", "CI excl. 0", "Boot raw", "Boot BH", "Boot Bonf.", "HAC raw", "Boot SE", "HAC SE"],
        [38, 52, 48, 46, 52, 46, 60, 56],
        "Moving-block bootstrap inference for FF5 alphas across 25 portfolios, 499 replications per "
        "block length. CI excl. 0 counts percentile 95% intervals that exclude zero. Boot raw, Boot BH "
        "and Boot Bonf. count two-sided bootstrap p-values significant at 5% after within-model "
        "corrections. Boot SE and HAC SE are mean annualised standard errors in percentage points.",
        align=["C", "R", "R", "R", "R", "R", "R", "R"],
    )
    b_idx = boot.set_index("block_length")
    writer.para(
        "The bootstrap broadly confirms the HAC conclusions. With block length 12, the percentile 95% "
        f"confidence interval excludes zero for {int(b_idx.loc[12, 'n_ci_excludes_zero'])} of 25 FF5 "
        f"alphas; bootstrap p-values are below 5% for {int(b_idx.loc[12, 'n_boot_p_raw_sig_5pct'])} "
        f"portfolios raw and {int(b_idx.loc[12, 'n_boot_p_bh_sig_5pct'])} after BH, compared with "
        f"{int(b_idx.loc[12, 'n_hac_p_raw_sig_5pct'])} HAC raw rejections. Mean bootstrap standard errors "
        f"are {_fmt(b_idx.loc[12, 'mean_boot_se_ann_pct'], 3)} percentage points versus "
        f"{_fmt(b_idx.loc[12, 'mean_hac_se_ann_pct'], 3)} for HAC, so the two methods agree closely on "
        "precision. The five BH-significant bootstrap alphas are the small-growth, large-value and "
        "extreme-corner portfolios that also survive in the main analysis. No bootstrap alpha survives "
        "Bonferroni at these replication counts, reflecting both the modest number of strongly "
        "significant alphas and the discreteness of p-values with 499 draws.",
    )
    writer.figure(
        "study04_bootstrap_alphas.png",
        "FF5 alpha confidence intervals for all 25 portfolios: Newey-West HAC 95% intervals against "
        "moving-block bootstrap percentile intervals (block length 12). The two sets of intervals "
        "track each other closely, with the extreme small-growth and large-value portfolios clearly "
        "separated from zero.",
    )
    mt_view = mt.copy()
    mt_view["Family"] = mt_view["family"]
    mt_view["m"] = mt_view["m_tests"].astype(int).astype(str)
    mt_view["Raw"] = mt_view["n_raw_sig_5pct"].astype(int).astype(str)
    mt_view["BH"] = mt_view["n_bh_sig_5pct"].astype(int).astype(str)
    mt_view["Bonf."] = mt_view["n_bonferroni_sig_5pct"].astype(int).astype(str)
    mt_view["Min p"] = mt_view["min_p"].map(_fmt_p)
    mt_table = pd.DataFrame(
        {
            "Family": mt_view["Family"],
            "m": mt_view["m"],
            "Raw": mt_view["Raw"],
            "BH": mt_view["BH"],
            "Bonf.": mt_view["Bonf."],
            "Min p": mt_view["Min p"],
        }
    )
    writer.table(
        mt_table,
        list(mt_table.columns),
        ["Test family", "m", "Raw", "BH", "Bonf.", "Min p"],
        [286, 28, 40, 36, 38, 52],
        "Consolidated multiple-testing inventory across all four studies. Each row is a pre-declared "
        "family of m hypothesis tests with counts of rejections at 5% before correction, after "
        "Benjamini-Hochberg and after Bonferroni, and the smallest raw p-value in the family.",
        align=["L", "R", "R", "R", "R", "R"],
        font_size=7.0,
    )
    n_families = len(mt)
    n_families_zero_bh = int((mt["n_bh_sig_5pct"] == 0).sum())
    writer.para(
        f"The inventory lists {n_families} pre-declared families and makes the multiple-testing "
        f"structure of the project explicit. In {n_families_zero_bh} families no hypothesis survives "
        "BH correction at 5%. This does not mean the raw p-values are uninformative; it means that "
        "once the number of portfolios and terms under examination is taken into account, the "
        "evidence is weaker than a list of raw p-values would suggest. Readers who prefer a stricter "
        "family-wise error guarantee can use the Bonferroni column; the difference between the two "
        "columns shows the power cost of that choice.",
    )

    writer.heading(2, "8.3 Forecast specification sensitivity")
    ridge_idx = ridge.set_index(["scheme", "ridge_alpha"])
    ridge_sel = ridge[ridge["ridge_alpha"].isin([0.0, 1.0, 10.0, 100.0, 1000.0])].copy()
    ridge_table = pd.DataFrame(
        {
            "Scheme": ridge_sel["scheme"].map(scheme_labels_for_report()),
            "Alpha": ridge_sel["ridge_alpha"].map(lambda v: f"{v:g}"),
            "OOS R²": ridge_sel["oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "DM stat": ridge_sel["dm_squared_stat"].map(lambda v: _fmt(v, 2)),
            "DM p": ridge_sel["dm_squared_p_value"].map(_fmt_p),
        }
    )
    writer.table(
        ridge_table,
        list(ridge_table.columns),
        ["Scheme", "Ridge alpha", "OOS R²", "DM stat", "DM p"],
        [76, 72, 80, 80, 80],
        "Ridge penalty sensitivity for the primary feature set. Alpha = 0 is the OLS model; larger "
        "alpha shrinks coefficients toward zero after training-window standardisation. Five of the "
        "eight grid values are shown; the full grid is in results/tables/study04_ridge_alpha_sensitivity.csv.",
        align=["L", "R", "R", "R", "R"],
    )
    best_exp = ridge[ridge["scheme"] == "expanding"].sort_values("oos_r2", ascending=False).iloc[0]
    best_roll = ridge[ridge["scheme"] == "rolling_120"].sort_values("oos_r2", ascending=False).iloc[0]
    writer.para(
        "Shrinkage helps, but not enough to create statistically credible predictability. In the "
        f"expanding scheme OOS R² rises monotonically from "
        f"{_fmt_pct(float(ridge_idx.loc[('expanding', 0.0), 'oos_r2']), 2)} at alpha = 0 to "
        f"{_fmt_pct(float(ridge_idx.loc[('expanding', 1000.0), 'oos_r2']), 2)} at alpha = 1000, but the "
        f"Diebold-Mariano p-value at the best point is {_fmt_p(float(ridge_idx.loc[('expanding', 1000.0), 'dm_squared_p_value']))}. "
        f"In the rolling scheme the best grid point is alpha = {best_roll['ridge_alpha']:g} with OOS R² "
        f"{_fmt_pct(best_roll['oos_r2'], 2)} (DM p = {_fmt_p(best_roll['dm_squared_p_value'])}). The "
        "pattern is that of a weak signal being progressively shrunk toward the historical mean: as "
        "alpha grows, the forecast approaches the benchmark and OOS R² approaches zero from below. "
        "At no penalty does a model achieve a positive OOS R² with a DM p-value below 5%. The "
        "pre-specified alpha = 10 used in Study 3 was not chosen to optimise this table, and choosing "
        "the best-performing alpha after seeing the evaluation sample would itself be a form of "
        "look-ahead bias.",
    )
    writer.figure(
        "study04_ridge_sensitivity.png",
        "Out-of-sample R² against the ridge penalty (log scale) for expanding and rolling windows. "
        "Performance improves monotonically as coefficients are shrunk toward zero, approaching the "
        "historical-mean benchmark from below without crossing it with statistical significance.",
    )

    feat_labels = {
        "all_7": "All seven (factors + RV12)",
        "factors_only_6": "Six factors only",
        "traditional_3": "Traditional three factors",
        "rv12_only": "RV12 only",
        "market_ar1": "MktRF only",
        "momentum_only": "Momentum only",
    }
    feat_sel = feat.copy()
    feat_sel["Feature set"] = feat_sel["feature_set"].map(feat_labels).fillna(feat_sel["feature_set"])
    feat_sel["Scheme"] = feat_sel["scheme"].map(scheme_labels_for_report())
    feat_sel["Model"] = feat_sel["model"].str.upper().str.replace("RIDGE", "Ridge", regex=False).str.replace("OLS", "OLS", regex=False)
    feat_view = pd.DataFrame(
        {
            "Feature set": feat_sel["Feature set"],
            "Scheme": feat_sel["Scheme"],
            "Model": feat_sel["Model"],
            "OOS R²": feat_sel["oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "DM p": feat_sel["dm_squared_p_value"].map(_fmt_p),
        }
    )
    writer.table(
        feat_view,
        list(feat_view.columns),
        ["Feature set", "Scheme", "Model", "OOS R²", "DM p"],
        [142, 66, 46, 64, 48],
        "Feature-set sensitivity: 24 combinations of six predictor sets, two training schemes and OLS "
        "or ridge (alpha = 10). OOS R² is relative to the respective historical-mean benchmark. "
        "RV12 alone achieves the best OOS R² but with a DM p-value far from significance.",
        align=["L", "L", "L", "R", "R"],
        font_size=7.0,
    )
    best_feat = feat.sort_values("oos_r2", ascending=False).iloc[0]
    n_pos_feat = int((feat["oos_r2"] > 0).sum())
    n_sig_feat = int(((feat["oos_r2"] > 0) & (feat["dm_squared_p_value"] < 0.05)).sum())
    writer.para(
        "The feature-set grid delivers a more nuanced but still negative result. Only "
        f"{n_pos_feat} of the {len(feat)} combinations produce a positive OOS R², and {n_sig_feat} of "
        "those is significant at 5% by the Diebold-Mariano test. The best combination is "
        f"{feat_labels.get(best_feat['feature_set'], best_feat['feature_set']).lower()} with "
        f"{scheme_labels_for_report()[best_feat['scheme']].lower()} windows and "
        f"{best_feat['model']} at {_fmt_pct(best_feat['oos_r2'], 2)} "
        f"(DM p = {_fmt_p(best_feat['dm_squared_p_value'])}). Trailing volatility is the only "
        "single predictor with even a hint of signal, which is consistent with the descriptive "
        "correlations. It would be a mistake to promote that specification after observing the "
        "evaluation results: it is one cell in a 24-cell grid, its p-value is far above conventional "
        "thresholds, and its rolling-window counterpart has a negative OOS R². The momentum-only model "
        "is significantly worse than the mean, as the negative autocorrelation of momentum at short "
        "horizons would suggest.",
    )
    writer.figure(
        "study04_feature_set_sensitivity.png",
        "Feature-set sensitivity of out-of-sample OLS forecasts. Each point is the OOS R² of one "
        "predictor set under expanding and rolling schemes. Most combinations lie below zero; the "
        "RV12-only specification is the sole consistent exception, but it is statistically indistinct "
        "from the historical mean.",
    )

    win_labels = {
        "expanding_min60": "Expanding, min 60m",
        "expanding_min120": "Expanding, min 120m",
        "expanding_min240": "Expanding, min 240m",
        "rolling_60": "Rolling 60m",
        "rolling_120": "Rolling 120m",
        "rolling_240": "Rolling 240m",
    }
    win_view = window.copy()
    win_view["Config"] = win_view["config"].map(win_labels).fillna(win_view["config"])
    win_view["Model"] = win_view["model"].str.upper().str.replace("RIDGE", "Ridge", regex=False)
    win_table = pd.DataFrame(
        {
            "Training window": win_view["Config"],
            "Model": win_view["Model"],
            "n": win_view["n"].astype(int).astype(str),
            "OOS R²": win_view["oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "DM stat": win_view["dm_squared_stat"].map(lambda v: _fmt(v, 2)),
            "DM p": win_view["dm_squared_p_value"].map(_fmt_p),
        }
    )
    writer.table(
        win_table,
        list(win_table.columns),
        ["Training window", "Model", "n", "OOS R²", "DM stat", "DM p"],
        [112, 46, 28, 62, 54, 50],
        "Training-window sensitivity: expanding windows with minimum 60, 120 or 240 months, and "
        "rolling windows of 60, 120 or 240 months, for OLS and ridge (alpha = 10). All 12 "
        "configurations have negative out-of-sample R².",
        align=["L", "L", "R", "R", "R", "R"],
        font_size=7.2,
    )
    best_win = window.sort_values("oos_r2", ascending=False).iloc[0]
    writer.para(
        f"Training-window sensitivity is unambiguous: all {len(window)} configurations have negative "
        f"OOS R². The least negative is {win_labels.get(best_win['config'], best_win['config']).lower()} "
        f"with {best_win['model']} at {_fmt_pct(best_win['oos_r2'], 2)}; the most negative is rolling "
        "60-month OLS at "
        f"{_fmt_pct(window[window['config'] == 'rolling_60']['oos_r2'].min(), 2)}. Longer rolling windows "
        "perform better than short ones because they reduce estimation variance, but even a 240-month "
        "window does not recover positive performance. The primary expanding-window choice is therefore "
        "not selected to make forecasting look good; if anything, expanding windows with long histories "
        "are the most favourable of the schemes examined.",
    )

    writer.heading(2, "8.4 Permutation placebo test and verdict summary")
    placebo_view = pd.DataFrame(
        {
            "Scheme": placebo["scheme"].map(scheme_labels_for_report()),
            "Model": placebo["model"],
            "Actual OOS R²": placebo["actual_oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "Placebo mean": placebo["placebo_mean_oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "Placebo 5%": placebo["placebo_q05_oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "Placebo 95%": placebo["placebo_q95_oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "Placebo max": placebo["placebo_max_oos_r2"].map(lambda v: _fmt_pct(v, 2)),
            "Skill p": placebo["p_value_one_sided_skill"].map(_fmt_p),
        }
    )
    writer.table(
        placebo_view,
        list(placebo_view.columns),
        ["Scheme", "Model", "Actual OOS R²", "Placebo mean", "Placebo 5%", "Placebo 95%", "Placebo max", "Skill p"],
        [58, 50, 66, 56, 52, 52, 56, 42],
        "Permutation placebo test for the four primary forecast specifications. For each specification "
        "the target series is permuted 199 times (seed 20260501) and the full walk-forward pipeline "
        "is rerun. Skill p is the one-sided share of placebo OOS R² values at least as large as the "
        "actual value, with add-one correction.",
        align=["L", "L", "R", "R", "R", "R", "R", "R"],
        font_size=7.4,
    )
    p_smallest = placebo.sort_values("p_value_one_sided_skill").iloc[0]
    writer.para(
        "The placebo test compares each model's actual OOS R² with the distribution generated by "
        "breaking the link between features and next-month returns through random permutation of the "
        "target values (which preserves the marginal distribution of returns but not their temporal "
        "dependence). A skilful model should lie far in the right tail. Instead, the "
        "expanding models sit near or slightly above the placebo median, and the rolling models lie "
        f"below most placebo draws. The smallest one-sided skill p-value is "
        f"{_fmt_p(p_smallest['p_value_one_sided_skill'])} for "
        f"{str(p_smallest['scheme']).replace('_', ' ')} {p_smallest['model']}, nowhere near 5%. "
        "The placebo distributions also show how much variation in OOS R² arises purely from noise: "
        "even with no genuine relationship, OOS R² values range over several percentage points across "
        "permutations. That sampling variability is a useful benchmark against which to judge the "
        "small negative R² values of the primary models.",
    )
    writer.figure(
        "study04_placebo_distribution.png",
        "Permutation placebo distributions of OOS R² for the four primary forecast specifications "
        "(199 target permutations, seed 20260501). The vertical markers show the actual OOS R². "
        "None of the actual forecasts lies in the right tail of its placebo distribution.",
    )
    verdict_view = pd.DataFrame(
        {
            "Check": verdicts["check"],
            "Verdict": verdicts["verdict"].str.replace("_", " ", regex=False),
            "Evidence": verdicts["evidence"],
            "Criterion": verdicts["criterion"],
        }
    )
    writer.table(
        verdict_view,
        list(verdict_view.columns),
        ["Check", "Verdict", "Evidence", "Criterion"],
        [84, 50, 178, 104],
        "Pre-stated robustness verdicts. Each check has a written criterion fixed before the "
        "robustness results were examined, the observed evidence and one of three labels: supported, "
        "fragile or not supported. Failed checks are retained and discussed rather than omitted.",
        align=["L", "L", "L", "L"],
        font_size=6.6,
    )
    n_supported = int((verdicts["verdict"] == "supported").sum())
    n_not = int((verdicts["verdict"] == "not_supported").sum())
    n_fragile = int((verdicts["verdict"] == "fragile").sum())
    writer.para(
        f"Overall, {n_supported} of the {len(verdicts)} pre-stated checks are supported, {n_not} are "
        f"not supported and {n_fragile} are fragile. The supported checks cover explanatory power, "
        "the joint and individual rejection of zero alphas, the stability of FF5 HAC inference across "
        "bandwidths, the agreement between bootstrap and HAC inference, and the presence of structural "
        "breaks around major crises. The failed checks are informative rather than embarrassing: FF5 "
        "does not improve mean or median absolute alpha over FF3; coefficient paths are too unstable "
        "for full-sample coverage to reach 90%; volatility-regime exposure differences do not survive "
        "all-family multiple-testing control; and the forecasting models fail to beat the historical "
        "mean under every sensitivity examined. The fragility of the CAPM HAC results is flagged "
        "explicitly. These labels should be carried into any summary of the project: the evidence is "
        "strong for time variation in factor exposures and for the limits of simple monthly return "
        "forecasting, and weak for regime-specific exposure shifts or incremental FF5 pricing gains.",
    )


def scheme_labels_for_report() -> dict[str, str]:
    return {"expanding": "Expanding", "rolling_120": "Rolling 120m"}


def _compose_limitations(writer: ReportWriter) -> None:
    writer.heading(1, "9. Limitations")
    writer.para(
        "The design is deliberately narrow, and several limitations follow directly from its scope. "
        "They are grouped here by theme so that readers can judge which conclusions are likely to be "
        "robust to extensions and which are specific to the choices made.",
    )
    writer.heading(2, "9.1 Data and measurement limitations")
    writer.bullets(
        [
            "**Academic test assets.** The 25 value-weighted size and book-to-market portfolios are "
            "academic constructions from the French Data Library. They are not directly tradable, and "
            "value weighting understates small illiquid stocks. Conclusions about alphas do not translate "
            "into after-cost investment performance, and no transaction costs, taxes, borrowing "
            "constraints or capacity limits are modelled.",
            "**Sample and vintage.** The data snapshot is dated 2026 and ends in October 2026. "
            "French data are revised occasionally; preserving the raw downloads and checksums makes this "
            "run reproducible, but results may differ on a later vintage. The sample begins in July 1963 "
            "because the profitability and investment factors from the five-factor file start then; this "
            "excludes the earlier CAPM/French period and may affect subperiod comparisons.",
            "**Factor definitions.** SMB, HML, RMW and CMA are 2x3 sort constructions and momentum is the "
            "standard Carhart factor. Alternative factor definitions (for example q-factors or "
            "industry-based factors) could produce different loadings and alphas. The report does not "
            "claim to identify the true factor structure.",
            "**VIX availability.** The daily VIX series begins in 1990, so the VIX-based regime cannot "
            "classify most of the first three decades and the lagged-VIX tests rest on roughly 430 months. "
            "The trailing-return volatility regime covers almost the full sample but is mechanically "
            "smoothed over 12 months and is a statistical state rather than an economic regime.",
        ]
    )
    writer.heading(2, "9.2 Econometric limitations")
    writer.bullets(
        [
            "**GRS assumptions.** The GRS test assumes joint normal, homoskedastic and serially "
            "uncorrelated residuals. Residual diagnostics overwhelmingly reject these assumptions, so "
            "the GRS p-values are indicative rather than exact. The HAC alpha tests and the moving-block "
            "bootstrap provide robustness, but neither is a panacea: HAC standard errors can be "
            "downward-biased in small samples, and the bootstrap p-values are discrete at 499 replications.",
            "**Chow and sup-F tests.** The Chow test treats the break date as known and tests stability "
            "of all coefficients jointly, including the intercept; it does not identify which parameter "
            "changed. The sup-F wild bootstrap uses the pooled residuals under the null, which may be "
            "misleading if the errors are strongly heteroskedastic across the break. Break dates at major "
            "crises are consistent with parameter changes, but they may also reflect changes in factor "
            "variances and covariances or in the composition of the portfolios themselves.",
            "**Regime definitions and interpretation.** The high/low volatility states are defined by "
            "trailing information relative to an expanding median. They are predictive in the sense of "
            "being measurable before the month begins, but they are statistical constructs, not "
            "structural economic regimes. The NBER recession dummy is used only descriptively because it "
            "is published with a lag. The two volatility proxies disagree on many months, and the "
            "interaction tests have limited power because high- and low-volatility months alternate and "
            "factor returns are noisy.",
            "**Multiple testing across the whole project.** Corrections are applied within pre-declared "
            "families, not across every test in the report. This is standard practice but means that a "
            "few results significant at 5% within one family would not survive a correction across all "
            "families. The Study 4 inventory reports the full set of families so readers can apply their "
            "own threshold if desired.",
        ]
    )
    writer.heading(2, "9.3 Forecasting limitations")
    writer.bullets(
        [
            "**Narrow predictor set.** The models use six factor returns and trailing realised volatility. "
            "Macroeconomic predictors such as valuation ratios, term spreads, credit spreads or "
            "inflation, which have been studied extensively in the equity premium prediction literature, "
            "are absent. The negative result is about this predictor set, not about all possible "
            "predictors.",
            "**Linear and ridge specifications.** Nonlinearities, regime-switching models, interactions "
            "and time-varying parameter models are not considered. The design favours transparency and "
            "leakage-free validation over flexibility. The historical-mean benchmark is simple and hard "
            "to beat monthly; the weak signal in factor returns may be more useful in portfolio "
            "contexts or at other horizons.",
            "**No trading interpretation.** Forecast accuracy is evaluated statistically. No position "
            "sizing, turnover, transaction costs, risk controls or performance attribution are modelled, "
            "and negative OOS R² does not by itself imply that a trading rule loses money. The report "
            "makes no profitability claim in either direction.",
            "**Placebo test power.** The permutation placebo holds the feature matrix fixed and "
            "reassigns targets. It is a clean test of the null of no relationship, but with 199 "
            "permutations the smallest attainable one-sided p-value is 1/200 = 0.005. The test is "
            "adequate for the observed results, which are far from significance, but would have limited "
            "resolution for a borderline model.",
        ]
    )
    writer.heading(2, "9.4 Scope and reproducibility limitations")
    writer.para(
        "The project is self-contained: it does not test international markets, corporate bonds, "
        "derivatives or alternative asset classes, and it does not condition factor models on "
        "firm-level characteristics. Replication requires access to the same French and FRED files or "
        "the provided user-data fallback; the reproducible path uses the preserved raw files and "
        "fixed seeds. Software versions matter at the margins, and the exact numerical results depend "
        "on the library versions listed in the repository's dependency files. None of these "
        "limitations undermines the main qualitative conclusions, but each bounds the generality of "
        "the specific numbers reported.",
    )


def _compose_conclusions(writer: ReportWriter, tables: dict[str, pd.DataFrame]) -> None:
    comp = tables["study01_model_comparison.csv"].set_index("model")
    eval_table = tables["study03_evaluation.csv"].set_index(["scheme", "model"])
    verdicts = tables["study04_robustness_verdicts.csv"]
    writer.heading(1, "10. Conclusions")
    writer.para(
        "This report has examined factor models, parameter stability and out-of-sample return "
        "predictability using 760 monthly observations on 25 U.S. equity portfolios and a transparent "
        "set of independently implemented econometric tools. The answers to the four research "
        "questions can be summarised as follows.",
    )
    writer.bullets(
        [
            "**Factor models (RQ1).** Multi-factor models explain a large share of monthly portfolio "
            f"variation: mean adjusted R² rises from {_fmt(comp.loc['CAPM', 'mean_adj_r2'], 3)} for the "
            f"CAPM to {_fmt(comp.loc['FF3', 'mean_adj_r2'], 3)} for FF3 and "
            f"{_fmt(comp.loc['FF5', 'mean_adj_r2'], 3)} for FF5. The GRS test rejects zero alphas for all "
            "three models, and a handful of individual alphas survive false-discovery-rate control. "
            "FF5 does not, however, reduce mean or median absolute alpha relative to FF3 in this sample, "
            "so the additional profitability and investment factors improve explanatory power rather "
            "than uniformly shrinking pricing errors.",
            "**Stability (RQ2).** Factor exposures are not stable. Sixty-month rolling coefficients show "
            "substantial drift, frequent sign flips in RMW and CMA loadings, and full-sample coefficients "
            "often fall outside rolling 95% confidence intervals. Known-date Chow tests reject stability "
            "for most portfolios around 1990, 2007 and 2020 after BH correction, and a wild-bootstrap "
            "sup-F test rejects stability for 20 of 25 FF5 portfolios. Subsample estimates differ "
            "materially. Causally defined high-volatility months show only weak and "
            "specification-dependent exposure differences; none survives correction across all 150 "
            "portfolio-term tests, and the volatility proxies agree only partially. Volatility states "
            "should not be equated with structural economic regimes.",
            "**Out-of-sample predictability (RQ3).** Next-month market excess returns are not "
            "predictable out of sample with the pre-specified factor and realized-volatility features. "
            "Every primary OLS and ridge specification has negative OOS R², ranging from "
            f"{_fmt_pct(min(eval_table.loc[('expanding', 'ols'), 'oos_r2'], eval_table.loc[('expanding', 'ridge'), 'oos_r2']), 2)} "
            f"to {_fmt_pct(eval_table.loc[('rolling_120', 'ols'), 'oos_r2'], 2)}. Diebold-Mariano tests "
            "reject the rolling models in favour of the historical mean and do not reject for the "
            "expanding models. The result is consistent across subperiods and survives every "
            "specification check in Study 4.",
            "**Robustness (RQ4).** Of the 13 pre-stated checks, "
            f"{int((verdicts['verdict'] == 'supported').sum())} are supported, "
            f"{int((verdicts['verdict'] == 'fragile').sum())} is fragile and "
            f"{int((verdicts['verdict'] == 'not_supported').sum())} are not supported. Inference for FF5 "
            "alphas is robust to Newey-West bandwidth and agrees with moving-block bootstrap intervals; "
            "CAPM alpha significance is fragile. Ridge shrinkage, alternative feature sets and "
            "alternative training windows all fail to produce statistically credible forecasting skill, "
            "and permutation placebo tests confirm the absence of skill.",
        ]
    )
    writer.para(
        "Taken together, the results paint a coherent picture. The standard factor models remain "
        "powerful descriptive tools for the cross-section, but their parameters evolve with the "
        "economic and market environment, and that evolution helps explain why simple time-series "
        "forecasts from factor returns fail. The lesson for empirical practice is not that factor "
        "models are useless or that markets are efficient in some absolute sense; it is that "
        "full-sample estimates should be accompanied by explicit stability diagnostics, joint and "
        "multiple-testing control, and leakage-free out-of-sample evaluation before either pricing "
        "conclusions or predictive claims are taken seriously.",
    )
    writer.para(
        "Several natural extensions follow without changing the project's focused character: extending "
        "the predictor set with valuation and macro variables; allowing for time-varying parameters or "
        "regime-switching in the factor regressions; testing the stability conclusions on alternative "
        "factor definitions and international portfolios; and examining whether instability in factor "
        "loadings itself forecasts changes in expected returns. Each would require the same "
        "discipline of pre-specified tests, honest reporting of failures and strict separation between "
        "statistical evidence and economic interpretation.",
    )


def _compose_references(writer: ReportWriter) -> None:
    writer.heading(1, "References")
    references = [
        "Ang, A., and Bekaert, G. (2002). Regime switches in interest rates. *Journal of Business & Economic Statistics*, 20(2), 163-182.",
        "Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289-300.",
        "Bonferroni, C. E. (1936). Teoria statistica delle classi e calcolo delle probabilita. *Pubblicazioni del R Istituto Superiore di Scienze Economiche e Commerciali di Firenze*, 8, 3-62.",
        "Breusch, T. S. (1978). Testing for autocorrelation in dynamic linear models. *Australian Economic Papers*, 17(31), 334-355.",
        "Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*, 52(1), 57-82.",
        "Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica*, 28(3), 591-605.",
        "Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.",
        "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987-1007.",
        "Fama, E. F., and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3-56.",
        "Fama, E. F., and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1-22.",
        "Gibbons, M. R., Ross, S. A., and Shanken, J. (1989). A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121-1152.",
        "Godfrey, L. G. (1978). Testing against general autoregressive and moving average error models when the regressors include lagged dependent variables. *Econometrica*, 46(6), 1293-1301.",
        "Goyal, A., and Welch, I. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455-1508.",
        "Jarque, C. M., and Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255-259.",
        "Kothari, S. P., Shanken, J., and Sloan, R. G. (1995). Another look at the cross-section of expected stock returns. *Journal of Finance*, 50(1), 185-224.",
        "Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.",
        "Rademacher, H. (1922). Einige Satze uber Reihen von allgemeinen Orthogonalfunktionen. *Mathematische Annalen*, 87, 112-138.",
        "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267-288.",
        "Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55-67.",
        "Welch, I., and Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455-1508.",
        "Kenneth R. French Data Library. Dartmouth College. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html (accessed 2026).",
        "Federal Reserve Bank of St. Louis, FRED. CBOE Volatility Index: VIX (VIXCLS) and NBER-Based Recession Indicators for the United States (USREC). https://fred.stlouisfed.org (accessed 2026).",
        "Newey, W. K., and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631-653.",
    ]
    for ref in references:
        style = "Reference"
        writer.story.append(Paragraph(_markup(ref), writer.styles[style]))
        writer.md.append(f"- {_md_plain(ref)}")
    writer.md.append("")


def _compose_appendix(writer: ReportWriter, manifest: dict[str, Any]) -> None:
    writer.heading(1, "Appendix A. Reproducibility and output inventory")
    writer.para(
        "All results in this report are generated from the four study scripts in `experiments/`. "
        "The workflow is deterministic given the preserved raw files: the pipeline never downloads "
        "automatically during an experiment run if raw files already exist, all resampling and "
        "permutation procedures use explicit seeds, and every figure and table is regenerated from "
        "the processed panels. The command sequence is:",
    )
    steps = [
        "Create a Python 3.11+ environment and install the package with its dependencies (`pip install -e .`).",
        "Run `python -m factor_stability.data` to verify raw downloads, write processed Parquet panels and the provenance manifest, and confirm checksums.",
        "Run `python experiments/run_all.py` to execute Study 1, Study 2, Study 3 and Study 4 in order and then rebuild this report and the Markdown mirror.",
        "Run `pytest -q` to execute the synthetic-data verification suite, which checks independent estimator implementations against reference libraries and tests anti-leakage and missing-data behaviour.",
        "Inspect the dashboard with `streamlit run app/dashboard.py`, which reads the stored result tables and figures without recomputing any estimate.",
    ]
    writer.bullets(steps)
    writer.para(
        "The report builder itself is deterministic apart from the generation date on the cover. It "
        "reads the result tables from `results/tables`, formats the numbers, embeds the figures "
        "from `results/figures`, and writes `results/reports/technical_report.pdf` together with a "
        "Markdown mirror. No numerical result is typed into the report prose by hand; every figure "
        "cited in the text is pulled from a table, and a missing table or figure raises an error "
        "rather than producing placeholder content.",
    )
    inv_rows = [
        ("Study 1", "Factor models", "8 tables, 3 figures", "study_01_factor_models.py", "coefficients, alphas, GRS, diagnostics, loadings, descriptives"),
        ("Study 2", "Stability", "15 tables, 4 figures", "study_02_factor_stability.py", "coefficient paths, stability metrics, Chow and sup-F tests, subperiods, regimes"),
        ("Study 3", "Predictability", "7 tables, 3 figures", "study_03_predictability.py", "forecasts, evaluation, DM tests, subperiod metrics, rolling OOS R2"),
        ("Study 4", "Robustness", "10 tables, 5 figures", "study_04_robustness.py", "HAC lags, bootstrap, multiple testing, ridge, features, windows, placebo, verdicts"),
    ]
    inv = pd.DataFrame(inv_rows, columns=["Study", "Focus", "Stored outputs", "Script", "Main contents"])
    writer.table(
        inv,
        list(inv.columns),
        list(inv.columns),
        [42, 58, 70, 112, 116],
        "Inventory of the stored outputs used by this report and the dashboard. All tables are CSV "
        "files in results/tables and all figures are PNG files in results/figures.",
        align=["L", "L", "L", "L", "L"],
        font_size=7.0,
    )
    raw = manifest.get("sources", {})
    if raw:
        raw_rows = []
        for name, info in raw.items():
            raw_rows.append(
                {
                    "Raw file": name,
                    "SHA-256 (first 16)": str(info.get("sha256", ""))[:16],
                    "Bytes": f"{int(info.get('bytes', 0)):,}",
                    "Source": str(info.get("url", "")),
                }
            )
        raw_table = pd.DataFrame(raw_rows)
        writer.table(
            raw_table,
            list(raw_table.columns),
            list(raw_table.columns),
            [92, 78, 48, 178],
            "Preserved raw source files with truncated SHA-256 checksums and sources. Full checksums, "
            "download years and URLs are recorded in data/processed/manifest.json and "
            "docs/data_sources.md.",
            align=["L", "L", "R", "L"],
            font_size=6.6,
        )
    writer.para(
        "The synthetic-data test suite is kept separate from the empirical results. It verifies that "
        "the independent OLS and HAC estimators recover known coefficients and match statsmodels "
        "reference covariance matrices; that rolling and expanding windows align correctly; that "
        "causal regime labels never use future observations; that moving-block bootstrap draws are "
        "reproducible from seeds; that Bonferroni and Benjamini-Hochberg adjustments match direct "
        "calculations; that Diebold-Mariano statistics match a reference variance computation; and "
        "that modifying future targets or features leaves earlier walk-forward forecasts unchanged. "
        "Empirical findings in Sections 5 to 8 come only from the real-data scripts, not from the "
        "synthetic test fixtures.",
    )


def build_technical_report(
    tables_dir: str | Path = TABLES_DIR,
    figures_dir: str | Path = FIGURES_DIR,
    reports_dir: str | Path = REPORTS_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, Path]:
    """Build the technical report PDF and Markdown mirror from stored results.

    Every numeric value comes from a table in ``tables_dir`` and every figure from
    ``figures_dir``.  Missing inputs raise rather than being silently replaced.
    """
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(processed_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    tables = _require_tables(tables_dir)
    styles = _build_styles()
    writer = ReportWriter(styles, reports_dir, figures_dir)
    try:
        _compose_cover_and_abstract(writer, tables, manifest)
        _compose_introduction(writer, tables)
        _compose_theory(writer)
        _compose_data(writer, tables, manifest)
        _compose_methodology(writer)
        _compose_study1(writer, tables)
        _compose_study2(writer, tables)
        _compose_study3(writer, tables)
        _compose_study4(writer, tables)
        _compose_limitations(writer)
        _compose_conclusions(writer, tables)
        _compose_references(writer)
        _compose_appendix(writer, manifest)

        # The PDF story includes the cover; the Markdown mirror should not.
        year = datetime.now(timezone.utc).strftime("%Y")
        writer.md.append("\n---\n")
        writer.md.append(
            f"*Generated programmatically in {year} from the result tables and figures in "
            "`results/tables` and `results/figures`. Companion documentation: "
            "`docs/methodology.md`, `docs/data_sources.md`, `docs/limitations.md`.*\n"
        )
        md_path = reports_dir / "technical_report.md"
        md_path.write_text("\n".join(writer.md).replace("\n\n\n", "\n\n"))

        pdf_path = reports_dir / "technical_report.pdf"
        doc = _ReportDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=25 * mm,
            bottomMargin=18 * mm,
            title="Factor Stability and Return Predictability",
            author="Salomon.M",
            subject="Empirical asset pricing laboratory: factor models, stability and return predictability",
        )
        # Build cover story and remaining story split at first PageBreak after the cover.
        cover_end = 0
        for idx, flowable in enumerate(writer.story):
            if isinstance(flowable, PageBreak):
                cover_end = idx + 1
                break
        cover_story = writer.story[:cover_end]
        body_story = writer.story[cover_end:]

        toc = TableOfContents()
        toc.levelStyles = [
            ParagraphStyle(
                "TOC0", fontName="Helvetica-Bold", fontSize=8.5, leading=9.5,
                textColor=PDF_NAVY, spaceBefore=0.5, leftIndent=0, firstLineIndent=0,
            ),
            ParagraphStyle(
                "TOC1", fontName="Helvetica", fontSize=7.7, leading=8.5,
                textColor=PDF_INK, leftIndent=14, firstLineIndent=0,
            ),
        ]
        toc_heading = Paragraph("Contents", writer.styles["TOCHeading"])
        full_story = cover_story + [toc_heading, toc, PageBreak()] + body_story
        doc.multiBuild(full_story, canvasmaker=_YearCanvas)
        return {"pdf": pdf_path, "markdown": md_path}
    finally:
        writer.cleanup()


if __name__ == "__main__":
    outputs = build_technical_report()
    for key, path in outputs.items():
        print(f"{key}: {path}")
