"""Run the four studies in order and rebuild the technical report.

Each study is executed in a fresh Python interpreter from the repository root
using the same interpreter that launched this script.  Study scripts write
their tables and figures to ``results/tables`` and ``results/figures``; the
report builder then reads those stored outputs and writes the PDF and Markdown
report to ``results/reports``.

Usage (from the repository root, after ``python -m factor_stability.data``)::

    python experiments/run_all.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDIES = [
    "study_01_factor_models.py",
    "study_02_factor_stability.py",
    "study_03_predictability.py",
    "study_04_robustness.py",
]


def _run_step(label: str, command: list[str], display: str) -> None:
    """Run one pipeline step, streaming its output, and fail loudly on errors."""
    print(f"\n=== {label} ===", flush=True)
    print(f"$ {display}", flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    elapsed = time.perf_counter() - started
    print(f"--- {label} finished in {elapsed:.1f}s ---", flush=True)


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    required = [
        processed_dir / "factors.parquet",
        processed_dir / "portfolios.parquet",
        processed_dir / "macro.parquet",
        processed_dir / "manifest.json",
    ]
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required if not path.exists()]
    if missing:
        raise SystemExit(
            "Processed data are missing: "
            + ", ".join(missing)
            + ". Run `python -m factor_stability.data` from the repository root first."
        )

    started = time.perf_counter()
    for script in STUDIES:
        _run_step(
            script,
            [sys.executable, str(PROJECT_ROOT / "experiments" / script)],
            f"python experiments/{script}",
        )
    _run_step(
        "technical report",
        [sys.executable, "-m", "factor_stability.reporting"],
        "python -m factor_stability.reporting",
    )
    total = time.perf_counter() - started
    print(f"\nAll studies and the technical report finished in {total:.1f}s.")
    print("Tables:  results/tables")
    print("Figures: results/figures")
    print("Report:  results/reports/technical_report.pdf (and technical_report.md)")


if __name__ == "__main__":
    main()
