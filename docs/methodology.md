# Methodology

This document describes the econometric methods, assumptions, algorithms, numerical choices, verification and limitations of the **Factor Stability & Return Predictability** laboratory. It is the technical companion to the generated report (`results/reports/technical_report.pdf`). Provenance and sample construction are in `docs/data_sources.md`; the consolidated limitations are in `docs/limitations.md`.

## 0. Design principles

1. **Genuine data only.** Empirical results use the historical series described in `docs/data_sources.md`. Synthetic data (`src/factor_stability/validation.py`) are confined to the offline test suite.
2. **Independent implementations.** OLS, Newey–West HAC inference, rolling and expanding OLS, the moving-block bootstrap, multiple-testing corrections and out-of-sample forecast evaluation are implemented from their mathematical definitions in `estimation.py`, `inference.py` and `forecasting.py`. statsmodels, SciPy and scikit-learn appear in the tests as reference implementations, never as the estimator used by the studies (SciPy distributions are used for p-values).
3. **Strict chronology.** Every regime label, rolling window, expanding window, training split, scaler and model-selection decision uses only information available at the time of the forecast or label. Anti-leakage unit tests mutate future data and assert unchanged earlier outputs.
4. **Pre-stated criteria, no cherry-picking.** Robustness checks and their verdict thresholds are written in `experiments/study_04_robustness.py` before results are summarised. Failed checks are reported with a `not_supported` or `fragile` verdict rather than removed.
5. **No trading claims.** Forecast evaluation measures statistical accuracy relative to a historical-mean benchmark. Transaction costs, turnover, position sizing and implementation are out of scope.

Notation: `n` observations, `k` parameters including the intercept, `y` an `n`-vector, `X` an `n × k` design matrix, `u` the error vector, `e` residuals.

---

## 1. Ordinary least squares (`estimation.ols_fit`)

### Model and estimator

For each month `t = 1, …, n`,

```
y_t = β_0 + β_1 x_{1t} + … + β_p x_{pt} + u_t = x_t' β + u_t
```

with `x_t = (1, x_{1t}, …, x_{pt})'` and `k = p + 1`. The design matrix is checked for full column rank (`np.linalg.matrix_rank(X) == k`); otherwise a `ValueError` is raised. The estimator is

```
β̂ = (X'X)^{-1} X'y,       ŷ = X β̂,       e = y − ŷ
RSS = e'e,                  σ̂² = RSS / (n − k)
```

`(X'X)^{-1}` is computed by `np.linalg.inv` after the rank check and used both for `β̂` and for the sandwich "bread".

### Fit statistics

```
R²   = 1 − RSS / TSS
adj R² = 1 − (1 − R²) · (n − 1) / (n − k)
```

`TSS = Σ_t (y_t − ȳ)²` when the design contains a constant column, and `TSS = Σ_t y_t²` (uncentred) otherwise. The latter matches statsmodels' no-intercept convention and keeps auxiliary and window regressions with explicit intercept columns well defined.

### Classical inference

```
Var(β̂) = σ̂² (X'X)^{-1}
se_j = sqrt(Var(β̂)_{jj}),    t_j = β̂_j / se_j
p_j = 2 · P(T_{n−k} > |t_j|),    CI_j = β̂_j ± t_{0.975, n−k} · se_j
```

Degrees of freedom are `n − k` for all tests and intervals. If a standard error is zero the t-statistic and p-value are left missing rather than infinite.

### Assumptions

- Correct linear specification in parameters; no omitted variables correlated with included regressors.
- Strict exogeneity / predetermined regressors: `E[u | X] = 0`.
- No perfect collinearity; `n > k`.
- Classical inference additionally assumes spherical errors `Var(u | X) = σ² I` (homoskedasticity and no serial correlation); exact t and F distributions additionally require normal errors. With HAC inference only the first three assumptions are needed asymptotically.

### Numerical notes

- The implementation uses the normal equations rather than QR/SVD because matrices are small (`k ≤ 7` in all study regressions, `760` rows). The rank check catches singularity before inversion.
- Inputs are converted to `float64`; non-finite values raise `ValueError` rather than being dropped implicitly. Callers align and complete the data first.
- The `const` column, when requested, is prepended, so parameter index 0 is the intercept.

### Verification

- Exact recovery of known coefficients on noiseless synthetic data (`test_ols_fit_matches_normal_equations_on_noiseless_data`).
- Agreement of coefficients, standard errors, t-stats, p-values, confidence intervals, R² and adjusted R² with `statsmodels.OLS` with and without intercept (`test_ols_fit_matches_statsmodels_reference`, `test_ols_without_intercept_matches_statsmodels`).
- Input validation (rank deficiency, shape mismatch, non-finite values) and tidy output format.

### Limitations

Classical standard errors are reported in this project only as an internal diagnostic; all factor-model and regime-interaction inference uses Newey–West HAC. OLS is sensitive to outliers and to the specification of the factor set. Full-sample coefficients are averages over possibly different regimes (Study 2 quantifies this).

---

## 2. Newey–West HAC inference (`estimation.newey_west_cov`, `fit_hac`)

### Estimator

With scores `g_t = x_t e_t` and lag `ℓ`,

```
G_ℓ = Σ_{t=ℓ+1}^{n} g_t g_{t−ℓ}',       ℓ = 0, 1, …, L
S   = G_0 + Σ_{ℓ=1}^{L} (1 − ℓ/(L+1)) · (G_ℓ + G_ℓ')
V_HAC = (X'X)^{-1} S (X'X)^{-1} · n/(n−k)
```

The weight `w_ℓ = 1 − ℓ/(L+1)` is the Bartlett kernel. `S` is positive semi-definite because it is the weighted sum of rank-one outer products of the `G_ℓ + G_ℓ'` blocks, which correspond to a symmetric Toeplitz projection. The finite-sample factor `n/(n−k)` is applied when `use_correction=True`, matching statsmodels' `cov_hac_simple(..., use_correction=True)` and `get_robustcov_results(cov_type="HAC", maxlags=L, use_correction=True)`. Note that statsmodels' default `use_correction="hac"` applies a different degrees-of-freedom scaling; the tests compare against the explicit `use_correction=True` convention.

### Bandwidth

The default is the common Bartlett rule

```
L = floor(4 · (n/100)^{2/9})
```

which gives `L = 6` for `n = 760`. Study 4 re-estimates all alpha tests at `L ∈ {0, 3, 6, 12}` to check sensitivity.

### Inference

`se_j = sqrt(V_HAC,jj)`, `t_j = β̂_j / se_j`, two-sided p-values from a `t` distribution with `n − k` degrees of freedom, and symmetric 95% intervals using `t_{0.975, n−k}`. This follows the usual finite-sample practice in empirical asset pricing; the asymptotic justification is normal.

### Assumptions

- The regression is correctly specified with predetermined regressors.
- `{g_t}` is a covariance-stationary and weakly dependent (mixing) sequence with finite long-run covariance; typically requires finite fourth moments for the estimator's consistency.
- The bandwidth grows with `n` at an appropriate rate (`L = o(n^{1/4})` suffices for the Bartlett kernel in many settings; `L = o(n)` is the minimal condition for positive semi-definiteness).
- No assumption is made about the form of heteroskedasticity or serial correlation, but consistency is asymptotic.

### Numerical notes

The lag loop accumulates `scores[lag:].T @ scores[:-lag]`; the lag-0 term uses the symmetric `scores.T @ scores`. Memory is `O(nk)` and computation `O(L n k²)`, negligible for the problem sizes here. `lags` must satisfy `0 ≤ L < n`; the default is computed from the actual number of observations in the regression. The covariance matrix must have a nonnegative diagonal (up to `1e-12` numerical tolerance).

### Verification (`tests/test_estimation.py`)

- Agreement with statsmodels HAC (`maxlags=L`, `use_correction=True`) at several lags, including the default lag.
- `L = 0` reduces to White's heteroskedasticity-robust covariance scaled by `n/(n−k)`.
- Invalid lag values raise `ValueError`.
- The default bandwidth rule matches `floor(4 (n/100)^{2/9})` for representative `n`.

### Limitations

HAC standard errors are asymptotic and can be substantially downward biased in finite samples, especially with persistent regressors and residuals. The Bartlett kernel guarantees positive semi-definiteness but down-weights higher lags linearly. Alpha t-statistics in Study 1 rely on these intervals; Study 4 addresses fragility with the HAC lag sweep, a moving-block bootstrap (Section 10) and multiple-testing corrections. Serial correlation and heteroskedasticity tests in Section 4 reject the classical iid assumption for most portfolios, which is why HAC is the default rather than a refinement.

---

## 3. Factor models (`factor_models.py`)

### Models

For each of the 25 portfolio excess returns `R^e_{i,t}`:

```
CAPM:  R^e_{i,t} = α_i + β_i MktRF_t + ε_{i,t}
FF3:   R^e_{i,t} = α_i + β_i MktRF_t + s_i SMB_t + h_i HML_t + ε_{i,t}
FF5:   R^e_{i,t} = α_i + β_i MktRF_t + s_i SMB_t + h_i HML_t + r_i RMW_t + c_i CMA_t + ε_{i,t}
```

All coefficients and HAC inference come from `fit_hac`. Alphas are reported in monthly decimal units and annualised percentage points as `100 × 12 × α` (simple annualisation, not compounded). "Economic magnitude" refers to `|α|` in annualised percentage points; "statistical significance" refers to HAC t-tests and corrected p-values.

### Explanatory power and pricing errors

- Mean, median, minimum and maximum adjusted R² across the 25 portfolios; raw significant count (`p < 0.05`), BH and Bonferroni counts within each model's family of 25 alpha tests.
- Mean, median, root-mean-square and maximum absolute alpha (annualised pp).
- Loading summaries: mean, median, standard deviation across portfolios, share positive, share significantly positive/negative at 5%, mean t-statistic.

FF3 uses the `MktRF`, `SMB`, `HML` columns of the processed five-factor panel. The three-factor raw file is kept for provenance cross-checks; this is recorded in `docs/data_sources.md`.

### Gibbons–Ross–Shanken (GRS) joint test

With `T` months, `N = 25` assets, `K` factors, `α` the `N`-vector of intercepts, `Σ = (1/T) Σ_t e_t e_t'` the residual covariance matrix, `μ_f` the `K`-vector of factor means and `Ω_f = (1/T) Σ_t (f_t − μ_f)(f_t − μ_f)'`,

```
GRS = ((T − N − K)/N) · (α' Σ^{-1} α) / (1 + μ_f' Ω_f^{-1} μ_f)  ~  F(N, T − N − K)
```

under the null `α = 0`. The test assumes i.i.d. multivariate normal residuals and treats the factors as fixed. Residual diagnostics (below) reject normality and ARCH effects for essentially all portfolios, so GRS p-values are treated as approximate evidence of joint mispricing rather than exact finite-sample tests. For this sample `(N, T − N − K)` is `(25, 734)` for CAPM, `(25, 732)` for FF3 and `(25, 730)` for FF5.

### Residual diagnostics

For each portfolio regression (`fit.X` includes the intercept; `nlags = 6`):

- **Jarque–Bera**: `JB = (n/6)(S² + (K − 3)²/4) ~ χ²(2)`, asymptotic, via `scipy.stats.jarque_bera`; null of normality.
- **Breusch–Godfrey LM** (`breusch_godfrey_lm`): auxiliary regression of `e_t` on the original regressors and `e_{t−1}, …, e_{t−q}` using the `T = n − q` observations with available lags; `LM = T · R²_aux ~ χ²(q)`. The implementation uses the original X (including the intercept) and `q = 6` lagged residuals, and attaches the LM p-value. It is verified against a direct auxiliary-regression computation rather than statsmodels' `acorr_breusch_godfrey` (which has a `trim` convention difference).
- **Engle ARCH LM** (`arch_lm`): auxiliary regression of `e_t²` on an intercept and `q = 6` lagged squared residuals; `LM = T · R²_aux ~ χ²(q)`.
- **Durbin–Watson**: `DW = Σ_{t=2}^n (e_t − e_{t−1})² / Σ_t e_t²` (verified against statsmodels).
- Residual standard deviation, skewness and excess kurtosis.

These diagnostics do not alter the estimator; they document why classical i.i.d. inference is not used and why GRS is interpreted cautiously.

### Verification

`tests/test_factor_models.py` checks synthetic recovery of alphas and loadings, GRS on simulated data with zero and nonzero alphas, summary aggregation, and residual diagnostics on residuals with known autocorrelation, ARCH and non-normality. No empirical finding uses synthetic data.

### Limitations

- Full-sample coefficients and alphas are time averages; Study 2 shows substantial instability.
- The test assets are the 25 size/BM portfolios, not the full cross-section of individual stocks. Factor spans (e.g. momentum, profitability or investment details) are not expanded beyond FF5 plus a momentum extension elsewhere.
- Regression R² measures explained variance of portfolio returns, not whether a model prices all assets; GRS and alpha tests address the intercept restriction.
- Annualising monthly alphas by 12 is a linear rescaling; no compounding or transaction costs are involved.

---

## 4. Rolling and expanding regressions (`estimation.py`, `stability.py`)

For a window and date index `t_1 < … < t_n`:

- **Rolling** (`rolling_ols(y, X, window=w)`): for each `t = w−1, …, n−1`, fit OLS with intercept on observations `[t−w+1, t]` (indices inclusive). The output row is indexed by the date `t_j` of the last observation in the window. Requires `w > k`.
- **Expanding** (`expanding_ols(y, X, min_obs=m)`): for each `t = m−1, …, n−1`, fit on `[0, t]`. Output indexed by the last observation date. Requires `m > k`.

In this project `k = 6` (FF5 with intercept), `w = 60` for rolling and `m = 60` for expanding, so each path has `701` rows from June 1968 to October 2026. Window fits use classical standard errors; HAC is not used inside paths.

`factor_exposure_path` aligns the portfolio excess return and factor columns by date and fits the selected model. Study 2 uses FF5 for all 25 portfolios.

### Coefficient stability metrics (`coefficient_stability_metrics`)

For each portfolio and term:

- `full_coef`: full-sample HAC coefficient from the 760-month regression.
- `rolling_mean`, `rolling_sd` (sample standard deviation with `ddof=1`), `min`, `max`, `range = max − min`, `iqr = P75 − P25`.
- `frac_sign_flip`: share of windows whose coefficient has the opposite sign to `full_coef` (NaN if `full_coef = 0`).
- `frac_full_inside_95ci`: share of windows whose pointwise 95% confidence interval `coef ± t_{0.975, n_w−k} · se` contains `full_coef`.

Summary tables average these metrics across the 25 portfolios; `study02_stability_summary.csv` reports mean/median, maximum sign-flip share and minimum coverage.

### Interpretation caveats

- Overlapping windows induce high autocorrelation in the metric series; standard errors are not attached to coverage shares.
- Even under a stable data-generating process, a correctly calibrated 95% window interval contains the full-sample coefficient only about 95% of the time, and the full-sample coefficient itself is random. Coverage well below 95%, jointly with sign flips, is evidence of instability; the threshold used in Study 4 (`≥ 0.90` for every term) is a heuristic pre-stated criterion, not a formal test.
- Expanding-window coefficients mechanically converge toward the full-sample estimate as the window grows, so expanding paths are informative about early-sample drift but not independent evidence of stability.
- Failure of window coefficients to equal the full-sample value is not by itself a structural break; the break tests in Section 5 address that question directly.

### Verification

`test_rolling_ols_alignment_and_parameter_recovery`, `test_rolling_ols_does_not_use_future_observations`, `test_expanding_ols_alignment_and_causality`, and validation-error tests (window/min_obs constraints, rank issues). The anti-leakage tests change observations after a window end and verify the earlier path rows are unchanged.

---

## 5. Structural-break tests (`stability.py`)

### Known-date Chow test (`chow_test`)

For a break after `b` observations (`1 ≤ b ≤ n−1`, both regimes having more observations than parameters):

```
RSS_0 = RSS of pooled regression on all n observations
RSS_1 = RSS on observations 1..b
RSS_2 = RSS on observations b+1..n
F = [ (RSS_0 − RSS_1 − RSS_2) / k ] / [ (RSS_1 + RSS_2) / (n − 2k) ]  ~  F(k, n − 2k)
```

under the null of equal coefficients in both regimes, homoskedastic independent normal errors and a break date known a priori. Here `k` includes the intercept (`k = 4` for FF3, `k = 6` for FF5). If `break_date` is supplied, the first regime consists of months strictly before that date and the second from that date onward; the date must appear in the index after the first observation.

Study 2 tests `1973-12-31` (post-1973 oil shock), `1990-01-31` (start of the 1990s), `2007-08-31` (global financial crisis) and `2020-03-31` (COVID-19 shock) for FF3 and FF5 on all 25 portfolios: 8 families of 25 tests. BH and Bonferroni adjust within each model–event family.

Limitations: the Chow test conditions on a fixed break date and assumes homoskedastic, serially uncorrelated normal errors; those assumptions are rejected by diagnostics. Rejections therefore indicate coefficient change or heteroskedasticity; the sup-F test and subsample comparisons provide complementary evidence.

### Unknown-date sup-F test (`sup_f_break_test`)

The statistic is the maximum of the Chow F statistics over admissible split indices

```
b ∈ [ max(k+1, floor(trim·n)),  min(n−k−1, ceil((1−trim)·n)) ]
```

with `trim = 0.15`. For `n = 760`, `k = 6`, `b` runs from 114 to 646 (533 candidates). The candidate F statistics are computed with cumulative cross-products of `X'X`, `X'y` and `y'y`, avoiding a loop over regressions for each candidate and each bootstrap draw.

Because the break date is selected by maximising the statistic, the usual `F(k, n−2k)` critical values are invalid. The null distribution is approximated by a **Rademacher wild bootstrap** on the pooled regression: with `β̂` and residuals `ê` from the pooled regression,

```
y*_t = x_t' β̂ + ê_t · v_t,       v_t i.i.d. uniform on {−1, +1}
```

for each draw `t = 1, …, n`, the sup-F statistic is recomputed on `y*` against the same fixed regressors. The bootstrap p-value is

```
p = (1 + #{ F*_b ≥ F_obs }) / (B + 1)
```

with `B = 999` and seed `20260226` for all 25 portfolios. The test is applied to FF5 only. BH and Bonferroni correct across the 25 portfolio p-values.

Assumptions and limitations: regressors are treated as fixed; errors are assumed to be independent and symmetric (or at least have a distribution well approximated by Rademacher weights) and the wild bootstrap uses pooled residuals, so it shares some heteroskedasticity robustness but is not a full wild bootstrap for every alternative. The selected argmax date has wide sampling uncertainty; the modal break date (`2001-07-31`) is descriptive, not an estimate of an economic regime date. The 0.15 trim excludes breaks in the first and last 15% of the sample.

Study 4's verdict "structural breaks at crises" is based on known-date Chow BH rejections at the GFC and COVID dates; the sup-F resonances reinforce the qualitative conclusion but are not the criterion.

### Verification

`tests/test_stability.py` checks the Chow F formula against direct RSS computation, sup-F detection of a planted break with a bootstrap p-value below 0.05 under the alternative, failure to reject on stable data at a sensible rate, reproducibility of the bootstrap given the seed, and input validation.

---

## 6. Causally defined volatility regimes (`stability.py`)

**Terminology.** A "high-volatility state" here means a statistical state computed from past returns or past VIX. It is **not** a structural economic regime, and no causal economic interpretation is attached to it. NBER recessions are used only descriptively.

### Trailing realised volatility (`classify_realized_vol_regime`)

For month `t` with `w = 12`, `m_min = 24`:

```
m_t = sample SD (ddof=1) of MktRF over months t−w, …, t−1
q_t = median of { m_s : m_min ≤ s ≤ t }     (expanding window, min 24 observations)
state_t = "high" if m_t > q_t, else "low"
```

In code, `m_t` is `series.rolling(12).std(ddof=1).shift(1)` and `q_t` is `m.expanding(min_periods=24).median()`. Because `m_t` only uses returns strictly before `t`, and `q_t` only uses `m_s` for `s ≤ t` (each of which uses data before `s`), the label for month `t` uses no information from month `t` or later. Months with fewer than 12 prior returns or fewer than 24 volatility observations are left `NaN`: labels run from June 1966 to October 2026 (725 months: 313 low, 412 high).

### Lagged VIX (`classify_vix_regime`)

Using the monthly last daily VIX close `V_t` (`VIX_last`, measured at or before month-end `t`) with `lag = 1`, `min_history = 12`:

```
state_t = "high" if V_{t−1} > median({ V_{s−1} : 12 observations available up to t }), else "low"
```

Labels start in January 1991 (the first month with a lagged VIX and 12 observations in the expanding median) and cover 430 months: 240 low, 190 high. `VIX_mean` is kept in the processed macro panel for descriptive completeness but is not used for classification.

### Descriptive comparison and crosstabs

`summarize_regime` reports months, first/last dates, mean market excess return annualised (`mean × 12 × 100`), annualised volatility (`std(ddof=1) × sqrt(12) × 100`), and min/max monthly returns per state. `study02_regime_crosstabs.csv` cross-tabulates RV states against VIX states and RV states against NBER recession months. These tables are descriptive; they do not assert that volatility states coincide with recessions or structural regimes.

### Regime interaction test (`regime_exposure_test`)

For each portfolio and regime definition, with `D_t = 1` in high-volatility months:

```
R^e_t = a_low + b_low' f_t + D_t · (a_diff + d' f_t) + e_t
```

`b_high = b_low + d`; the high-minus-low difference for each term is the coefficient on `high` (alpha) or on `f_{jt} × high` (loadings). The regression uses Newey–West HAC inference with the default bandwidth on the sample where the regime label is defined (RV: 725 months minus none; VIX: 430 months). Families:

- 6 terms × 25 portfolios = 150 tests per regime definition (300 total).
- Per term (25 tests): raw, BH and Bonferroni within term.
- Across all 150 tests per regime: BH. RV has 24 raw rejections, 8 within-term BH rejections and 0 all-150 BH rejections; VIX has 14 raw, 4 within-term BH and 0 all-150 BH rejections (`study02_regime_test_summary.csv`; the RV all-150 family also appears in `study04_multiple_testing_summary.csv`).

### Verification

Tests mutate future returns and verify past labels are unchanged; verify the `shift(1)` and expanding-median formulas against a hand computation; verify `summarize_regime` arithmetic; verify that a synthetic regime-dependent loading is detected by `regime_exposure_test` and that HAC standard errors are used.

### Limitations

Volatility states are persistent and unbalanced; regime tests are conditional correlations, not identified structural causes. Different regime definitions disagree substantially (cross-tab: 169 low–low, 134 high–high, 56 low-RV/high-VIX, 71 high-RV/low-VIX among classified months), which is itself evidence that "high volatility" is definition-dependent. The all-term multiple-testing control is the relevant standard for claiming a regime effect; within-term BH is reported for transparency only.

---

## 7. Out-of-sample forecasting (`forecasting.py`)

### Target and features

The prediction target is next-month US market excess return:

```
y_{m+1} = MktRF_{m+1}
```

The forecast origin is month-end `m`. Features available at origin `m` are the six factor returns realised in month `m` and trailing 12-month realised market volatility through month `m`:

```
x_m = (MktRF_m, SMB_m, HML_m, RMW_m, CMA_m, Mom_m, RV12_m)
RV12_m = sample SD (ddof=1) of MktRF over months m−11, …, m
```

The panel has 748 rows: origins from June 1964 (first month with 12 months of returns) to September 2026, with targets July 1964 to October 2026. Features are never lagged relative to the origin, because the origin month's factor return is known at its month-end when the forecast for the next month is formed. In the row-by-row chronology, origin `m`'s target is `m+1`, and the model fitted at origin `m` uses training rows with indices `< t_m`, whose targets are dated at most `m`; the test row's target `m+1` is never used in fitting or scaling.

### Walk-forward splits (`walk_forward_indices`)

For `n` panel rows and `initial_train = 120`:

- Test rows `t = 120, …, n−1` (628 rows, target dates July 1974 to October 2026).
- **Expanding**: training rows `[0, t)`.
- **Rolling 120**: training rows `[t−120, t)`.

The test row is never in its own training set. There is no random shuffling, no k-fold cross-validation, no look-ahead in feature construction, and no scaling estimated on the full sample.

### Forecast models

- **Historical mean benchmark** (`model="mean"`): `ŷ_{m+1} = (1/|train|) Σ_{i∈train} y_i`, recomputed at each origin for the appropriate scheme.
- **OLS** (`ols_predict`): linear regression with intercept on the 7 features, solved from the normal equations on the training rows; the same forecast for each test row.
- **Ridge** (`ridge_predict`): minimise over `(c, β)`

  ```
  Σ_{i∈train} (y_i − c − z_i' β)² + α ||β||²
  ```

  where `z_i` standardises each feature using **training-only** means and population standard deviations (`ddof=0`); zero-variance features are left unscaled (`std = 1`). The intercept `c` is not penalised. The closed-form solution centres `y` and `z`:

  ```
  c = ȳ_train,   β = (Z'Z + α I)^{-1} Z' (y − ȳ_train),   ŷ = c + z_test' β
  ```

  Primary penalty `α = 10`, fixed before looking at evaluation results; Study 4 sweeps `α ∈ {0, 0.1, 1, 10, 50, 100, 500, 1000}` and reports the sensitivity. Selecting `α` on the evaluation sample would be look-ahead bias, which is why the primary result uses the pre-declared value.

### Evaluation metrics

For evaluation months `t = 1, …, n_eval` with actual `y_t`, forecast `ŷ_t` and benchmark forecast `b_t`:

```
MSE = (1/n_eval) Σ (y_t − ŷ_t)²
RMSE = sqrt(MSE)
MAE = (1/n_eval) Σ |y_t − ŷ_t|
bias = (1/n_eval) Σ (ŷ_t − y_t)
OOS R² = 1 − Σ (y_t − ŷ_t)² / Σ (y_t − b_t)²          (Campbell–Thompson)
MSE reduction (%) = 100 · (1 − MSE_model / MSE_benchmark)
```

OOS R² is computed **within each scheme** against that scheme's own historical-mean benchmark. The benchmark's OOS R² is 0 by construction. Negative OOS R² means larger squared error than the benchmark. All primary OLS/ridge specifications have negative OOS R² in this sample.

### Diebold–Mariano test (`inference.diebold_mariano`)

For a loss function `L` (squared error or absolute error), `d_t = L_model,t − L_benchmark,t`:

```
DM = d̄ / SE_HAC(d̄)
```

where `SE_HAC(d̄)` is the Newey–West HAC standard error of the mean of `d_t` (OLS of `d` on a constant, default lag rule `L = 6`), and the two-sided p-value uses the standard normal distribution. Positive DM means the model has higher loss than the benchmark, so small p-values favour the benchmark. Study 3 reports DM for both squared and absolute losses; `study03_dm_tests.csv` contains all eight rows.

Limitations: the DM statistic ignores parameter-estimation uncertainty, and the models nest the historical mean; the asymptotic normal approximation can be optimistic or conservative depending on the loss and dependence structure, and forecasts are for overlapping horizons of one month (no overlap issue) but can have non-Gaussian loss differentials. Rolling specifications have significantly *higher* loss than the benchmark; that is evidence against them rather than evidence of skill.

### Subperiods and rolling OOS R²

`subperiod_forecast_metrics` re-evaluates within pre-specified target-date windows: July 1974 to December 1990 (198 months), January 1991 to December 2007 (204), January 2008 to October 2026 (226). OOS R² in each cell uses the benchmark within the same subperiod and scheme. `rolling_oos_r2` computes a trailing 60-month OOS R² against the benchmark for each model and scheme.

### Verification (`tests/test_forecasting.py`)

- Panel target alignment (`target` is next month's `MktRF`; RV12 is trailing, not forward-looking) and future-return invariance of features.
- `walk_forward_indices` chronology (train end equals test index; expanding start 0; rolling start `t−window`; validation errors).
- OLS prediction matches the OLS estimator and recovers a known linear relationship.
- Ridge predictions match `sklearn.linear_model.Ridge` fitted on the training set with training standardisation (no penalty on intercept), and test-set independence from future rows.
- Walk-forward forecasts for mean, OLS and ridge match manual training-window arithmetic; **anti-leakage tests** mutate future targets and future features and assert earlier forecasts are unchanged.
- Metric formulas, evaluation alignment by target date within scheme, DM against the benchmark, subperiod metrics and rolling OOS R².

---

## 8. Moving-block bootstrap (`inference.py`, Study 4)

### Resampling scheme

For a sample of `n` time-ordered rows and block length `b` (`1 ≤ b ≤ n`):

1. Let `n_blocks = ceil(n / b)`.
2. Draw `n_blocks` block starts independently and uniformly from `{0, 1, …, n − b}`.
3. Concatenate the contiguous index blocks `[s, s+1, …, s+b−1]` for each start, and truncate to the first `n` indices.

This is the standard moving-block bootstrap (Künsch). Blocks are sampled with replacement and overlap across the original sample. `moving_block_indices` uses `numpy.random.default_rng(seed)`, so paths are exactly reproducible given `n`, `b`, `n_boot` and `seed`.

For paired response/regressor data (`bootstrap_ols`), the same index path is applied to `y` and `X` (pairs are kept together), an intercept is added, and OLS is refitted on each bootstrap sample; rank-deficient draws raise an error.

### Confidence intervals and p-values

For each portfolio's FF5 alpha, with `B = 499` replications per block length `b ∈ {6, 12, 24}`:

- Percentile 95% CI: `[q_{0.025}(α*), q_{0.975}(α*)]`.
- Two-sided bootstrap p-value for `H0: α = 0`:

  ```
  p_boot = min(1, 2 · min( (1 + #{α* ≤ 0})/(B+1), (1 + #{α* ≥ 0})/(B+1) ))
  ```

- BH and Bonferroni adjustments within each block length across the 25 portfolios.
- Comparison against HAC p-values (`L = 6`) and a count of HAC-significant alphas.
- Seeds: `20260415 + idx·10 + b`, where `idx` is the portfolio's position in the column order.

### Assumptions and limitations

- Validity requires approximate stationarity and weak dependence; block length should grow with `n` but be short relative to `n` to retain cross-sample variability. Results across `b = 6, 12, 24` are reported to show sensitivity rather than selecting one.
- The bootstrap distribution of OLS coefficients conditions on the observed regressors being resampled jointly; it is not a wild bootstrap and does not impose the null (p-values use the centred-at-zero bootstrap distribution, a common but approximate percentile convention).
- With `B = 499`, Monte Carlo error in p-values near 0.05 is non-trivial; count-disagreement with HAC (6–8 of 25 vs 7 of 25 raw) is within this tolerance.
- Bootstrap CIs for alphas are annualised percentage points; mean bootstrap SEs (0.739/0.757/0.769 pp) are close to the mean HAC SE (0.746 pp), which is the intended "bootstrap vs HAC" robustness check.

### Verification (`tests/test_inference.py`)

Reproducibility with a fixed seed, exact block structure and truncation, statistic evaluation, coverage of an iid mean, bootstrap OLS reproducibility and average agreement with full-sample OLS, and validation errors.

---

## 9. Multiple-testing corrections (`inference.py`)

- **Bonferroni**: `p_adj,i = min(m · p_i, 1)`.
- **Benjamini–Hochberg** step-up q-values: sort `p_(1) ≤ … ≤ p_(m)`; compute `q_(i) = min( m · p_(j) / j : j ≥ i )` (monotone from the largest rank) and cap at 1; map back to the original positions. A hypothesis is declared significant at FDR level `q` when `q_adj ≤ q` (equivalently `p_(i) ≤ i q / m`).
- Both functions reject non-finite or out-of-range p-values and empty input returns empty output. BH matches `statsmodels.stats.multitest.multipletests(method="fdr_bh")` up to numerical tolerance; order preservation with unsorted input is tested.

**Families used in this project** (`results/tables/study04_multiple_testing_summary.csv`, 25 families):

- Study 1: 25 alpha tests within each model (CAPM, FF3, FF5) — 3 families.
- Study 2: Chow tests within each model–event (FF3 and FF5 × 4 dates) — 8 families; sup-F across 25 portfolios — 1 family; regime interactions per term per regime definition (6 terms each for RV and VIX) — 12 families; plus the pooled all-150-test RV family — 1 family. The pooled all-150-test VIX family is reported in `study02_regime_test_summary.csv` (0 BH rejections) rather than duplicated in the consolidated inventory.
- Total: 3 + 8 + 1 + 12 + 1 = 25 families in `study04_multiple_testing_summary.csv`. Corrections are applied within pre-declared families, not across the entire report. Raw p-values are always shown alongside adjusted values.

---

## 10. Robustness and placebo protocol (Study 4)

All thresholds are stored with each verdict in `results/tables/study04_robustness_verdicts.csv`. There are 13 checks; verdicts are `supported`, `fragile` or `not_supported`. Failed checks remain in the table and are discussed in the report.

| Check | Criterion (fixed in advance) | Purpose |
| --- | --- | --- |
| S1 explanatory power | Mean adjusted R² increases monotonically from CAPM to FF5 | Factor-model fit ordering |
| S1 pricing-error reduction FF5 vs FF3 | FF5 mean **and** median `|α|` both lower than FF3 | Does FF5 buy smaller pricing errors? |
| S1 residual pricing errors | GRS rejects zero alphas jointly at 5% for FF5 | Joint mispricing evidence |
| S1 HAC lag sensitivity (FF5) | Raw and BH significant counts each vary by at most 2 alphas across lags {0,3,6,12} | Fragility of FF5 alpha inference |
| S1 HAC lag sensitivity (CAPM) | Same criterion for CAPM | Fragility of CAPM alpha inference |
| S4 bootstrap vs HAC alphas | Block-12 bootstrap and HAC raw-significant counts agree within ±3 alphas | Inference cross-check |
| S2 coefficient stability | All FF5 terms have rolling-window 95% CI coverage of the full-sample coefficient `≥ 0.90` | Parameter stability |
| S2 structural breaks at crises | At least half of portfolios reject FF5 stability at both GFC (2007-08-31) and COVID (2020-03-31) after BH | Known-date breaks |
| S2 volatility-regime exposures | At least 10% of regime interactions (15 of 150) survive all-term BH correction | Regime dependence of loadings |
| S3 OOS predictability vs historical mean | At least one primary specification has OOS R² > 0 with DM p < 0.05 | Out-of-sample skill |
| S3 ridge vs OLS predictability | At least one ridge penalty has OOS R² > 0 with DM p < 0.05 | Regularisation benefit |
| S3 feature-set sensitivity | At least one feature set has OOS R² > 0 with DM p < 0.05 | Alternative predictors |
| S3 placebo/permutation test | At least one specification beats 95% of placebo OOS R² values (p < 0.05) | Chance calibration |

Additional robustness analyses (not verdict checks):

- **HAC lag sweep**: FF5/CAPM/FF3 alpha tests at `L ∈ {0, 3, 6, 12}`; raw, BH, Bonferroni counts and mean |t|.
- **Bootstrap**: block lengths `6, 12, 24`, 499 reps, seeds as in Section 8.
- **Ridge penalty**: `α ∈ {0, 0.1, 1, 10, 50, 100, 500, 1000}` for expanding and rolling schemes; primary `α = 10`.
- **Feature sets**: all 7 features; six factors only; traditional three (MktRF, SMB, HML); RV12 only; MktRF only; momentum only. Each with OLS and ridge, expanding and rolling: 24 cells.
- **Training windows**: expanding min 60/120/240; rolling 60/120/240; OLS and ridge: 12 cells. Different minimum windows produce different evaluation lengths (`n = 688, 628, 508`); each is evaluated against its own benchmark over its own evaluation period.

### Permutation placebo test

For each of `B = 199` replications (seed `20260501`, one permutation stream shared across specifications), the **target column** of the forecast panel is permuted (`rng.permutation` of the 748 target values) while features and dates are kept. Permuting the target destroys any genuine feature–target relationship while preserving the marginal distribution of returns. For each permuted panel the entire walk-forward pipeline is rerun — benchmark, OLS and ridge forecasts for both expanding and rolling-120 schemes — and the OOS R² is computed exactly as in the actual data. The one-sided p-value for forecast skill is

```
p_skill = (1 + #{ OOS R²_placebo ≥ OOS R²_actual }) / (B + 1)
```

Caveats: permuting the target breaks any time-series dependence in the target (including any autocorrelation), so the placebo is a test of no association between features and target rather than a full null of unpredictable returns with the same autocorrelation; because the target is permuted before panel construction, its relationship to the feature dates is destroyed by design. No actual specification lies in the right tail: the smallest p-value is 0.140 for expanding ridge.

---

## 11. Reproducibility, seeds and software

- Seeds: Study 2 sup-F `20260226`; Study 4 bootstrap `20260415 + idx·10 + block_length`; Study 4 placebo `20260501`; synthetic test fixtures fixed in `tests/conftest.py` and individual tests.
- Determinism: given the preserved raw files in `data/raw`, the studies and report rebuild identically apart from the years printed on the report cover and in the generated manifests. `experiments/run_all.py` runs the studies in order and then the report builder.
- Environment: Python ≥ 3.11; NumPy, SciPy, pandas, statsmodels, scikit-learn, Matplotlib, Plotly, Streamlit, PyArrow, ReportLab, pytest (see `pyproject.toml` / `requirements.txt`).
- Tests: 83 offline synthetic/reference tests across 7 files; they require no network and do not use the empirical data for assertions (the data tests use temporary synthetic CSV/Parquet files). Run with `pytest -q`; warnings from `RuntimeWarning` are configured as errors in `pyproject.toml`.
- Reference libraries appear only in tests: statsmodels (`OLS`, HAC, Durbin–Watson, BH), scikit-learn (`Ridge`), direct auxiliary-regression formulas for Breusch–Godfrey/ARCH.

## 12. What would count as evidence for predictability or regime dependence?

This project was designed so that negative results cannot be confused with weak tests by accident:

- **Forecast skill** requires a positive OOS R² relative to the historical mean *and* a DM p-value below 0.05 (or, in the robustness grid, a pre-declared cell meeting both). The primary OLS/ridge α = 10 specifications fail; the ridge/feature sensitivity cells that turn slightly positive (RV12-only expanding ridge +0.55%, `α = 1000` expanding +0.33%) have DM p-values 0.438 and 0.394 and are selected only after seeing the full grid, so they do not count as skill. Placebo tests confirm the actual specifications are not unusual skill.
- **Regime-dependent exposures** require interaction terms to survive BH across all 150 tests for one regime definition. None do, for either definition. Within-term BH yields isolated cells (SMB under RV12, HML/RMW/CMA under VIX) that are not robust to the full family.
- **Structural instability** is supported for many portfolios by known-date Chow and sup-F tests after correction, but the sup-F bootstrap p-value uses only 999 draws, has a minimum attainable p-value of `1/1000 = 0.001`, and the argmax break dates are imprecisely estimated.
- **Model improvement** requires lower mean and median |alpha| for FF5 than FF3, which fails in this sample even though R² rises.

These criteria and the resulting verdicts are recorded in `results/tables/study04_robustness_verdicts.csv` (5 supported, 7 not supported, 1 fragile).
