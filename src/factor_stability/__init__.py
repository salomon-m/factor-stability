"""Factor Stability & Return Predictability.

A compact empirical asset pricing and financial econometrics package.
The public modules are:

- :mod:`factor_stability.data` — data acquisition, parsing, validation and
  reproducible processed datasets.
- :mod:`factor_stability.estimation` — independent OLS, Newey-West HAC,
  rolling and expanding-window regressions.
- :mod:`factor_stability.inference` — independent moving-block bootstrap,
  multiple-testing corrections and forecast-comparison tests.
- :mod:`factor_stability.factor_models` — CAPM, Fama-French three- and
  five-factor time-series regressions, diagnostics and GRS test.
- :mod:`factor_stability.stability` — rolling/expanding exposures, structural
  breaks, look-ahead-free volatility regimes and regime-interaction tests.
- :mod:`factor_stability.forecasting` — chronological walk-forward return
  forecasting with mean, OLS and ridge benchmarks.
- :mod:`factor_stability.validation` — synthetic data generators used to
  verify the mathematical implementation independently of the empirical data.
- :mod:`factor_stability.reporting` — tables, figures, Markdown and PDF
  technical report generation from stored experiment results.
"""

__version__ = "0.1.0"
