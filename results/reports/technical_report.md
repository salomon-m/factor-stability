
---

# Factor Stability & Return Predictability

### Technical Report

*Data snapshot: 1963-07-31 to 2026-10-31 (760 monthly observations). Generated programmatically from the result tables; no hand-entered numbers.*

# Abstract

We study whether standard factor models explain the cross-section of U.S. equity returns, whether the estimated exposures are stable over time, and whether factor information predicts the next month's market return out of sample. The sample comprises 25 value-weighted size and book-to-market portfolios over 760 months from July 1963 to October 2026, together with the CRSP value-weighted market excess return and the Fama-French, momentum, VIX and NBER recession series needed for the tests. All estimators used for inference and forecasting are implemented independently and checked against reference implementations on synthetic data.

Three results stand out. First, explanatory power rises sharply from the CAPM (mean adjusted R² of 0.732) to FF3 (0.910) and FF5 (0.915), and the GRS test rejects zero alphas for every model. However, FF5 does **not** reduce the cross-sectional mean or median absolute alpha relative to FF3 in this sample (1.09 pp vs 1.07 pp on average; 0.82 pp vs 0.73 pp at the median), so extra factors buy explanatory power rather than uniformly smaller pricing errors.

Second, exposures are not stable. Sixty-month rolling windows produce material coefficient variation, sign flips in RMW and CMA, and full-sample coefficients outside rolling 95% confidence intervals 20-30% of the time for the characteristic factors. Known-date Chow tests reject stability for most portfolios at the 1990, 2007 and 2020 break dates after false-discovery-rate control, and a wild-bootstrap sup-F test rejects stability for 20 of 25 FF5 portfolios. Causally defined high-volatility states show only weak, specification-sensitive evidence of exposure shifts: no regime interaction survives Benjamini-Hochberg correction across all 150 portfolio-term tests. Third, out-of-sample predictability is absent: every OLS and ridge specification has a negative out-of-sample R² relative to the historical mean, with the best primary specification at -1.46% (MSE reduction). The Diebold-Mariano tests never reject in favour of the forecasting models, and permutation placebo tests confirm that the forecasts are not unusually skilful.

> **Key findings at a glance**
> - **Explanatory power:** mean adjusted R² CAPM 0.732, FF3 0.910, FF5 0.915; GRS p-values 3.81e-11, 3.05e-09 and 1.29e-07.
> - **Pricing errors:** FF5 has 5/25 Benjamini-Hochberg-significant alphas at 5% and a mean absolute alpha of 1.09 pp; FF3 has 5/25 and 1.07 pp.
> - **Stability:** FF5 rolling-window coefficient paths and structural-break tests point to time-varying exposures, especially around major market events; subsample alphas also vary materially.
> - **Predictability:** OLS and ridge forecasts of next-month MktRF lose to the historical mean in both expanding and rolling schemes (OOS R² from -9.46% to -1.46%).
> - **Robustness:** 5 of 13 pre-stated checks are supported, 7 are not supported and 1 is fragile. Moving-block bootstrap interval estimates broadly agree with HAC (block-12 95% CIs exclude zero for 6/25 FF5 alphas; bootstrap raw significant 6/25 vs HAC 7/25).

---

# 1. Introduction and motivation

Asset pricing theory predicts that expected returns on risky assets are determined by their exposure to systematic sources of risk. The capital asset pricing model (CAPM) reduces those sources to a single market factor; multi-factor models add size, value, profitability, investment and momentum characteristics as proxies for additional priced risks or behavioural premia. Empirical tests of these models face three recurring difficulties. First, tests are joint: many portfolios are examined at once, so chance findings multiply. Second, the exposures estimated from historical data may change as firms, industries and macroeconomic conditions change, which weakens both full-sample inference and any attempt to forecast from the model. Third, apparent predictive power is fragile when features, scaling choices and model selection use information that would not have been available in real time.

This laboratory is organised around four questions that map directly to four studies.

- **RQ1 - Factor models.** How much of the variation in the 25 size and book-to-market portfolios is explained by the CAPM, FF3 and FF5? Which alphas are statistically and economically significant after joint and multiple-testing corrections?
- **RQ2 - Stability.** Are the estimated factor exposures stable through time? Is there evidence of structural breaks at major crisis dates or at unknown dates, do subsamples differ, and do causally defined high- and low-volatility regimes shift exposures?
- **RQ3 - Out-of-sample predictability.** Do factor returns and trailing realised volatility forecast next-month market excess returns better than the historical mean under strict walk-forward validation with no look-ahead?
- **RQ4 - Robustness.** Do the answers depend on the Newey-West bandwidth, the inference method, the ridge penalty, the feature set, the training window or chance? All checks are reported, including those that fail.

The scope is deliberately focused. The project does not build a trading strategy, does not claim transaction-cost-adjusted profitability, and does not search over a large universe of factors or test assets. Instead it provides a transparent, reproducible set of econometric experiments in which every number can be traced to a stored table, every resampling step is seeded, and every core estimator is coded from first principles and verified on synthetic data against established libraries. The companion documents `docs/methodology.md`, `docs/data_sources.md` and `docs/limitations.md` give the full equations, provenance details and caveats; this report summarises the design, results and interpretation.

## 1.1 Summary of findings

The main empirical conclusions can be stated compactly. The factor models explain the cross-section well, but the improvement from FF3 to FF5 is concentrated in explanatory power rather than in lower average pricing errors: mean adjusted R² rises from 0.732 for CAPM to 0.910 for FF3 and 0.915 for FF5, while mean absolute annualised alpha falls from 2.33 pp to 1.07 pp and then rises slightly to 1.09 pp. The GRS test rejects the null of zero alphas for all three models (CAPM p = 3.81e-11, FF3 p = 3.05e-09, FF5 p = 1.29e-07), and a minority of individual portfolios retain significant alphas after Benjamini-Hochberg control.

Stability is the more striking theme. Rolling and expanding coefficients for the characteristic factors move considerably, several small-cap and value portfolios experience sign reversals, and both known-date and unknown-date break tests reject parameter constancy for most of the cross-section. The FF5 sup-F test rejects at 5% for 20/25 portfolios raw and 20/25 after Benjamini-Hochberg correction, with a median estimated break near the early 2000s. Regime comparisons reveal some exposure differences in high versus low trailing-volatility states, but none survives correction across the full family of 150 portfolio-term tests.

For forecasting, the conclusion is negative and consistent across specifications. Out-of-sample R² against the historical mean is negative for all four primary OLS and ridge specifications, ranging from -9.46% to -1.46%. Diebold-Mariano tests reject equal squared-error loss for the rolling specifications in favour of the historical mean, but never reject in favour of the models for the expanding specifications. A permutation placebo test yields one-sided p-values between 0.140 and 0.755, so the forecasts do not outperform random reassignment of the target. The robustness verdict table records 5 supported, 7 not-supported and 1 fragile checks out of 13.

The remainder of the report is structured as follows. Section 2 reviews the factor framework and the econometric logic of the tests. Section 3 describes the data, sample construction and provenance. Section 4 sets out the econometric methods, including the independent implementations, causal regime construction and anti-leakage forecasting protocol. Sections 5 to 8 present Studies 1 to 4. Section 9 discusses limitations and Section 10 concludes. Appendix A lists the reproducibility workflow and output inventory.

# 2. Factor theory and test assets

## 2.1 From the CAPM to multi-factor models

The CAPM starts from mean-variance investors and a single risky market portfolio. In excess return form, the expected excess return on asset i is proportional to its market beta:

$$ E[R_i - R_f] = \beta_i \, E[R_m - R_f], \qquad \beta_i = \frac{\mathrm{Cov}(R_i, R_m)}{\mathrm{Var}(R_m)}. $$

If the market portfolio is efficient, no other characteristic should predict expected excess returns once beta is accounted for. Fama and French (1993) add size (SMB) and book-to-market (HML) factors, and Fama and French (2015) add profitability (RMW) and investment (CMA) factors. In a K-factor model the expected excess return on asset i satisfies

$$ E[R_i - R_f] = \sum_{k=1}^{K} \beta_{ik} \, E[F_k]. $$

The factors can be motivated as proxies for non-traded systematic risks in an approximate stochastic discount factor, or as compensation for limits to arbitrage and behavioural patterns. The empirical content used in this project does not require choosing between those interpretations. It asks whether returns line up with the factor exposures, and whether the resulting pricing errors are small enough and stable enough to be economically meaningful. Momentum (Carhart, 1997) is not part of the three core models because it is not one of the Fama-French five factors, but the momentum return is included as a forecasting feature and in the factor descriptive tables as an extension.

For each portfolio, the time-series regression used to estimate exposures and pricing errors is

$$ R_{i,t} - R_{f,t} = \alpha_i + \sum_{k=1}^{K} \beta_{ik} F_{k,t} + \varepsilon_{i,t}, \qquad t = 1, \dots, T. $$

The intercept alpha measures the average monthly excess return not explained by the factors. A positive alpha indicates that the portfolio earned more than its factor exposures would justify under the model; a negative alpha indicates the reverse. Because the factors are returns in excess of the risk-free rate (or zero-investment long-short portfolios), the regression intercept is directly interpretable as an annualised pricing error once multiplied by 12 and expressed in percentage points.

## 2.2 Joint tests and economic significance

Individual t-tests on 25 alphas create a multiple-testing problem even when the regressions are correctly specified. A joint test is therefore essential. We implement the Gibbons, Ross and Shanken (1989) GRS test, which evaluates the null that all N alphas are zero simultaneously under the assumption that residuals are joint normal, homoskedastic and serially uncorrelated:

$$ \mathrm{GRS} = \frac{T-N-K}{N} \, \frac{\hat{\alpha}' \hat{\Sigma}^{-1} \hat{\alpha}}{1 + \bar{f}' \hat{\Omega}^{-1} \bar{f}} \sim F_{N,\,T-N-K}, $$

where T is the number of months, N the number of portfolios, K the number of factors, alpha-hat the vector of estimated intercepts, Sigma-hat their residual covariance matrix and f-bar and Omega-hat the sample mean and covariance matrix of the factors. Because residual normality and homoskedasticity are strong assumptions for monthly equity returns, we treat the GRS result as one piece of evidence, report Newey-West HAC t-statistics for individual alphas, and apply both the Bonferroni and Benjamini-Hochberg corrections. The latter controls the false discovery rate rather than the family-wise error rate and is less conservative when many hypotheses are tested.

Statistical significance is also separated from economic significance. A monthly alpha of 0.10 percentage points is 1.2 percentage points annualised; whether that is large depends on the portfolio's volatility, its factor exposures and the trading costs needed to exploit it. We report annualised alphas in percentage points, the mean and median absolute alpha, the root-mean-square alpha, and the maximum absolute alpha so that both the average pricing error and its dispersion are visible. No claim of implementable profitability is made anywhere in the report: the portfolios are academic value-weighted sorts, and transaction costs, taxes, short-sale constraints and capacity are outside the scope.

## 2.3 Test assets and the limits of the design

The primary test assets are the 25 value-weighted portfolios formed as the intersection of five size groups and five book-to-market groups. The spread in average returns and in factor loadings across these portfolios makes them a demanding cross-section for the CAPM and a natural benchmark for FF3 and FF5. The portfolios are value-weighted, so small illiquid stocks receive limited weight; this mitigates micro-cap noise but also means that results are not a direct test of small-stock anomalies. The factors themselves are constructed from overlapping sorts of the same broad U.S. equity universe, so the explanatory power of the models is partly mechanical. That fact does not invalidate the exercise, but it does mean that high R² should not be read as independent confirmation that the factors price all risks.

The design also abstracts from several real-world complications: time-varying factor risk premia, conditioning information, estimation error in factor loadings, transaction costs, international evidence and alternative factor definitions. Sections 9 and 10 return to these limitations. Keeping the design narrow and transparent is what allows the stability and forecasting questions to be answered without confounding them with model-selection choices.

# 3. Data, sample and provenance

## 3.1 Sources and vintage

All asset returns come from the Kenneth R. French Data Library. Four monthly files were downloaded and preserved unchanged in `data/raw`: the five-factor two-by-three file (`F-F_Research_Data_5_Factors_2x3_CSV.zip`), the three-factor file (`F-F_Research_Data_Factors_CSV.zip`), the momentum factor (`F-F_Momentum_Factor_CSV.zip`) and the 25 size and book-to-market portfolios (`25_Portfolios_5x5_CSV.zip`, section *Average Value Weighted Returns -- Monthly*). The CAPM and FF3 factors are obtained from the five-factor and three-factor files; the three-factor file is retained for provenance cross-checks. The macro series come from the Federal Reserve Bank of St. Louis FRED service: the CBOE volatility index (series VIXCLS, daily closes) and the NBER-based recession indicator (series USREC, monthly). The files were retrieved in 2026, and the common sample runs from 1963-07-31 to 2026-10-31, giving 760 complete monthly observations for factors and portfolios.

Raw downloads are never edited. The preprocessing module reads each archive directly, computes a SHA-256 checksum and writes the parsed monthly panels, together with a JSON manifest recording source URLs, download years, sample dates, transformations and missing-value counts. The processed panels are stored as Parquet in `data/processed`. Every table in this report is derived from these processed files through the four study scripts; no external number is entered by hand.

**Table 1.** Processed monthly panels. Rows are month-end observations from the common factor/portfolio calendar. Missing counts are taken from the provenance manifest; no observations are imputed.

| Dataset | Variables | Rows | Missingness | Processed file |
| --- | --- | --- | --- | --- |
| Factors | MktRF, SMB, HML, RMW, CMA, Mom, RF | 760 | No gaps in common sample | factors.parquet |
| Portfolios | 25 value-weighted size x book-to-market excess returns | 760 | 0 portfolio-month gaps | portfolios.parquet |
| Macro | VIX_mean, VIX_last, Recession | 760 | VIX: 318 months before 1990; Recession: 0 | macro.parquet |

## 3.2 Transformations and sample characteristics

French monthly returns are reported in percent and are divided by 100 to obtain decimal monthly returns. Portfolio excess returns equal each portfolio's value-weighted monthly return minus the one-month Treasury bill rate (RF) from the five-factor file. The momentum return is merged by month-end date. Daily VIX closes are aggregated to calendar-month mean and last available close; the regime classification uses the monthly last close, lagged one month. The monthly USREC indicator is mapped to month-end and used only for descriptive comparison, never as a causal regime input or forecasting feature. Dates are normalised to month-end. Rows with any missing factor or portfolio observation are removed only after missing counts are recorded; in this run 0 rows were dropped.

**Table 2.** Descriptive statistics of monthly factor returns, July 1963 to October 2026 (760 months). Means and volatilities are annualised by multiplying monthly values by 12 and by the square root of 12 respectively. Momentum is an extension used in forecasting, not one of the core models.

| Factor | Mean (% p.a.) | Volatility (% p.a.) | Min month (%) | Max month (%) | Skewness | Excess kurtosis | Months |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MktRF | 7.17 | 15.43 | -23.19 | 16.10 | -0.49 | 1.74 | 760 |
| SMB | 2.18 | 10.46 | -15.53 | 18.54 | 0.36 | 3.09 | 760 |
| HML | 3.58 | 10.28 | -13.87 | 12.84 | 0.09 | 2.17 | 760 |
| RMW | 2.92 | 8.00 | -18.93 | 13.04 | -0.29 | 10.02 | 760 |
| CMA | 3.02 | 7.21 | -7.11 | 9.00 | 0.26 | 1.33 | 760 |
| Mom | 7.11 | 14.60 | -34.36 | 18.05 | -1.28 | 9.36 | 760 |
| RF | 4.35 | 0.90 | 0.00 | 1.35 | 0.68 | 0.85 | 760 |

The market excess return averaged 7.17% per year with 15.43% annualised volatility, and momentum averaged 7.11% per year with 14.60% volatility. The momentum series has the most negative skewness (-1.28) and the heaviest tails after RMW (excess kurtosis 10.02 for RMW and 9.36 for momentum). Non-normal residuals are therefore expected in the regressions below, which is one reason the analysis does not rely on classical OLS standard errors alone.

**Table 3.** Cross-sectional distribution of portfolio return statistics across the 25 size and book-to-market portfolios. Each row summarises one statistic; for example, the mean row reports how the annualised mean return varies across portfolios.

| Statistic | Mean | Median | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| Annualised mean return (%) | 9.08 | 9.40 | 3.88 | 13.32 |
| Annualised volatility (%) | 19.72 | 19.85 | 15.08 | 27.60 |
| Worst month (%) | -28.72 | -29.08 | -34.77 | -22.25 |
| Best month (%) | 26.35 | 26.04 | 16.07 | 43.36 |
| Skewness | -0.32 | -0.39 | -0.56 | 0.14 |
| Excess kurtosis | 2.52 | 2.42 | 1.34 | 4.87 |

Average returns range from 3.88% per year for SMALL LoBM to 13.32% for SMALL HiBM. Volatility ranges from 15.08% for ME5 BM3 to 27.60% for SMALL LoBM. The size and value spreads are clearly visible; whether the CAPM or multi-factor models can explain them is the subject of Study 1.

## 3.3 Missingness, user-provided data and reproducibility

Missing observations are handled transparently. The VIX series is unavailable before 1990, so 318 of the 760 months have a missing VIX level. The recession dummy is complete. Because the trailing realised-volatility regime requires a 12-month return window and an expanding median with a 24-month minimum history, 35 months at the start of the sample are left unclassified; the lagged VIX regime leaves 330 months unclassified, of which the pre-1990 period accounts for the bulk. The main factor regressions use no macro variables and therefore retain all 760 months. Missing French sentinel values (`-99.99` and `-999`) and FRED blank or dot entries are converted to `NaN`; no interpolation, forward filling or synthetic observation is used anywhere in the pipeline.

The pipeline also supports user-supplied data as a fallback, which is useful for replication on other markets or for offline testing. `load_user_factors` accepts wide-format CSV or Parquet files with monthly dates and columns `Mkt-RF` (or `MktRF`), `SMB`, `HML`, `RMW`, `CMA`, `Mom` and `RF`; `load_user_portfolios` accepts a date column plus at least two return columns. Calling `prepare_data(user_factors_path=..., user_portfolios_path=...)` writes the same processed Parquet files and manifest, records SHA-256 checksums and marks the source as `user_provided`. The offline test suite exercises both CSV and Parquet inputs, percent-to-decimal conversion, excess-return construction and manifest generation using synthetic data.

To regenerate everything from the repository root, run `python -m factor_stability.data` (reusing existing raw downloads unless `refresh=True`), then `python experiments/run_all.py`, which executes the four studies in order and builds this report. Source URLs, raw-file checksums and byte sizes are recorded in `data/processed/manifest.json` and in `docs/data_sources.md`; table-level results are written to `results/tables` and figures to `results/figures`.

# 4. Econometric methodology

This section states the estimators and testing protocols compactly. Full derivations, assumptions, numerical notes and verification details for the independent implementations are given in `docs/methodology.md`. Four principles guide the design: (i) estimators are implemented from their mathematical definitions and checked against reference libraries only on synthetic data; (ii) time-series procedures use only information available at each date; (iii) resampling and simulation use fixed seeds; and (iv) all tests, including those that fail, are reported.

## 4.1 OLS and Newey-West HAC inference

For each portfolio and model, let y be the T-vector of monthly excess returns and X the T-by-(K+1) design matrix containing a column of ones and the K factor returns. The OLS estimator and residuals are

$$ \hat{\beta} = (X'X)^{-1} X'y, \qquad \hat{u}_t = y_t - x_t'\hat{\beta}. $$

Under the classical assumptions the covariance matrix of beta-hat is sigma-squared times (X'X)^{-1}, with sigma-squared estimated by the residual sum of squares divided by T - K - 1. That assumption fails for monthly portfolio returns, which display strong heteroskedasticity, fat tails and time-varying volatility. We therefore report Newey-West (1987) heteroskedasticity- and autocorrelation-consistent (HAC) standard errors in all main regressions:

$$ \hat{V}_{\mathrm{HAC}} = \frac{n}{n-k}(X'X)^{-1}\hat{S}(X'X)^{-1}, \qquad g_t = x_t \hat{u}_t, $$

$$ \hat{S} = \hat{\Gamma}_0 + \sum_{l=1}^{L}\left(1-\frac{l}{L+1}\right)(\hat{\Gamma}_l + \hat{\Gamma}_l'), \qquad \hat{\Gamma}_l = \sum_{t=l+1}^{n} g_t g_{t-l}'. $$

The Bartlett kernel guarantees a positive semi-definite long-run covariance estimate. The bandwidth rule is L = floor(4 (n/100)^(2/9)), which equals 6 for n = 760. The finite-sample factor n/(n-k) matches statsmodels' `use_correction=True` convention; we note explicitly that statsmodels' default `use_correction='hac'` uses a different scaling, and the test suite verifies our covariance matrix against the corrected reference to machine precision. Inference uses t distributions with n - k degrees of freedom. We do not use HAC at lag zero in the main tables because it would ignore serial correlation and ARCH effects that the residual diagnostics strongly reject; lag sensitivity is examined in Study 4.

Residual diagnostics are reported for every regression: the Durbin-Watson statistic, a Breusch-Godfrey LM test with six lags, Engle's LM test for ARCH with six lags, the Jarque-Bera normality test and residual skewness and excess kurtosis. Our Breusch-Godfrey statistic is computed from the standard auxiliary regression of residuals on the original regressors and six lagged residuals; it is verified in the tests against a direct auxiliary regression rather than against statsmodels' default routine, which uses a different trimming convention. The diagnostics are used to interpret the reliability of each estimator, not to select models or discard observations.

## 4.2 Rolling and expanding regressions

To study parameter stability, the same factor regression is re-estimated on moving windows. A rolling regression of width W at month t uses observations from t - W + 1 through t; an expanding regression starts from the first sample month and grows through t:

$$ \hat{\beta}_t^{(W)} = \left(\sum_{s=t-W+1}^{t} x_s x_s'\right)^{-1}\sum_{s=t-W+1}^{t} x_s y_s, \qquad \hat{\beta}_t^{exp} = \left(\sum_{s=1}^{t} x_s x_s'\right)^{-1}\sum_{s=1}^{t} x_s y_s. $$

Each fitted coefficient is indexed by the date of the final observation in its window, so the rolling series begins at month 59 for W = 60. Rolling windows of 60 months and expanding windows with a minimum of 60 months are used in Study 2 for all 25 portfolios and all FF5 coefficients, giving 701 windows per coefficient. Four stability metrics are computed: the standard deviation of the coefficient path, the mean range (range is the maximum minus the minimum coefficient over the path), the share of windows whose sign differs from the full-sample coefficient sign, and the share of windows whose pointwise 95% confidence interval (using the window regression's classical standard error and t critical value) contains the full-sample coefficient. The last metric is a descriptive calibration check, not a formal test of equality.

## 4.3 Structural-break tests

Known-date breaks are tested with the Chow (1960) F statistic. For a candidate split that leaves b observations before the break and n - b after, let RSS_pooled be the residual sum of squares of the single full-sample regression and RSS_split the sum of the two regime residual sums of squares. With k parameters including the intercept,

$$ F_{\mathrm{Chow}} = \frac{(\mathrm{RSS}_{\mathrm{pooled}} - \mathrm{RSS}_{\mathrm{split}})/k}{\mathrm{RSS}_{\mathrm{split}}/(n-2k)} \sim F_{k,\,n-2k}. $$

Four break dates are examined for FF3 and FF5 on every portfolio: December 1973 (end of the post-war fixed-exchange-rate period and first oil shock), January 1990 (start of the 1990s cycle and the beginning of the modern VIX sample), August 2007 (onset of the global financial crisis) and March 2020 (COVID-19 shock). These dates are specified in advance, so the tests are not data-mined; the trade-off is that a true break near, but not exactly at, the chosen month may be missed. For that reason we also run an unknown-date sup-F test on the FF5 regressions. The statistic is the maximum Chow F over candidate splits in the central 70% of the sample (trim 15% at each end). Its null distribution is approximated with 999 Rademacher wild-bootstrap draws on the pooled residuals, seeded with 20260226, and the p-value uses the add-one correction (1 + exceedances)/(B + 1).

For every family of 25 portfolio tests (each model-event Chow family, and the sup-F family), we report raw p-values, Benjamini-Hochberg adjusted q-values and Bonferroni adjusted p-values. The break date identified by the sup-F test is the argmax split; it is a statistical estimate of the most likely location of a shift in the regression coefficients, not proof that an economic regime changed at that date.

## 4.4 Causally defined volatility regimes

Study 2 asks whether factor exposures differ between high- and low-volatility market states. The regimes are constructed so that no future information enters the classification at time t.

For the trailing-realised-volatility definition, RV12_t is the sample standard deviation of monthly market excess returns over months t-11 through t. The regime label assigned to month t is based on the previous month's RV12: month t is high if RV12_(t-1) exceeds the expanding median of RV12 up to t-1, and low otherwise. The expanding median requires at least 24 historical observations. The one-month shift ensures that the state used to explain the return in month t was known before month t began. For the alternative definition, the VIX level is the last available daily close in month t-1, and month t is high if that lagged VIX exceeds its expanding median with a minimum of 12 months of history. The classification is deliberately simple and reproducible; it should be understood as a statistical volatility state, not as a structural economic regime.

Exposure differences are tested with an interaction regression estimated on months with a valid regime label. Let D_t equal one in high-volatility months and zero in low-volatility months. For each model term j,

$$ r_t = a + b'f_t + D_t\,(c + d'f_t) + e_t. $$

The coefficient c measures the high-minus-low difference in alpha, and each element of d measures the high-minus-low difference in a factor loading. The regression is estimated by OLS with Newey-West standard errors (L = 6), so the difference test accounts for serial correlation and heteroskedasticity. Each regime definition produces 25 portfolios times 6 terms = 150 difference tests for FF5. We report raw rejections, Benjamini-Hochberg rejections within each term family (25 tests), Bonferroni within each term family, and Benjamini-Hochberg across the full 150-test family. The NBER recession dummy (USREC) is cross-tabulated against the volatility states for interpretation only; it is never used to define a regime or to filter the sample.

## 4.5 Out-of-sample forecast design

Study 3 forecasts the next month's market excess return. Let MktRF_(m+1) be the target and let the predictors at origin month m be the six factor returns observed in month m (MktRF, SMB, HML, RMW, CMA, Mom) and RV12_m, the trailing 12-month standard deviation of MktRF through month m. The forecast panel is built only after 12 months of returns are available, leaving 748 origin months from June 1964 to September 2026 and 748 target months from July 1964 to October 2026. The first out-of-sample forecast targets July 1974, using an initial training window of 120 months (July 1964 to June 1974), and the evaluation ends with the October 2026 target, giving 628 forecasts per model and scheme.

The historical-mean benchmark forecasts the training-window mean of the target. The linear regression model estimates

$$ \hat{y}_{m+1} = \hat{\alpha} + \hat{\beta}' x_m, \qquad \hat{\beta} = \arg\min_{\alpha,\beta}\sum_{s \in \mathcal{T}_m}(y_{s+1} - \alpha - \beta' x_s)^2. $$

The ridge regression model minimises the same sum of squared errors plus an L2 penalty. Features are standardised using the mean and standard deviation of the training window only, and the intercept is not penalised:

$$ \hat{\beta}_{\mathrm{ridge}} = \arg\min_{\beta}\sum_{s \in \mathcal{T}_m}\left(y_{s+1} - \bar{y} - \beta'(z_s - \bar{z})\right)^2 + \lambda \|\beta\|_2^2, \qquad \lambda = 10. $$

Two training schemes are compared: expanding windows starting in July 1964, and rolling windows of 120 months. In both cases the training set for target month m+1 contains only origin months s <= m whose targets are already realised; the test observation's target is never in its own training set. No feature selection, scaling parameter, ridge penalty or model choice uses evaluation-period data. The ridge penalty lambda = 10 is pre-specified from a broad grid explored only in Study 4, not tuned on the evaluation sample. The walk-forward algorithm, standardisation and anti-leakage properties are covered by explicit unit tests that alter future targets or features and verify invariance of earlier forecasts.

Forecast accuracy is measured by mean squared error (MSE), mean absolute error (MAE) and the out-of-sample R-squared of Goyal and Welch (2008), which compares the model's cumulative squared error with that of the historical-mean benchmark:

$$ R^2_{OOS} = 1 - \frac{\sum_{m}(y_{m+1} - \hat{y}_{m+1})^2}{\sum_{m}(y_{m+1} - \hat{y}^{\mathrm{bench}}_{m+1})^2}. $$

A negative value means the model has a larger squared error than the benchmark. Forecast comparisons use the Diebold-Mariano (1995) test on squared and absolute loss differentials with a Newey-West variance and six lags. The test statistic is oriented so that a positive value means the model has higher loss than the benchmark, and a small p-value therefore indicates that the benchmark is better; negative values indicate the model is better. Trailing 60-forecast-window OOS R-squared series and three non-overlapping evaluation subperiods (July 1974 to December 1990, January 1991 to December 2007, January 2008 to October 2026) are reported as stability diagnostics. Forecast performance is a statistical exercise only; no portfolio, trading rule or profitability claim is made.

## 4.6 Resampling, multiple testing and robustness protocol

The moving-block bootstrap preserves short-range dependence by resampling consecutive blocks of observations. For a series of length n and block length b, indices are drawn by sampling block starting points uniformly from 0 to n - b, concatenating blocks and truncating to n. We rerun the full FF5 regression on each bootstrap sample to obtain distributions of the intercept and slopes. Study 4 uses block lengths 6, 12 and 24 months, 499 replications per portfolio and block length, and deterministic per-portfolio seeds derived from a base seed (20260415). Percentile 95% intervals and two-sided bootstrap p-values based on the share of draws on either side of zero are compared with Newey-West HAC intervals and p-values.

Multiple-testing corrections are applied to pre-declared families. With raw p-values p_(1) <= ... <= p_(m), the Bonferroni adjusted p-value is min(1, m p_(i)), and the Benjamini-Hochberg adjusted q-value controls the false discovery rate at level q:

$$ q_{(i)} = \min_{j \geq i}\left\{\min\left(1, \frac{m}{j} p_{(j)}\right)\right\}. $$

Bonferroni controls the probability of any false rejection; Benjamini-Hochberg is less conservative and is the primary correction in the tables, with Bonferroni reported alongside. Families are kept separate (within model, within event, within term) because they answer distinct questions; a combined correction across all tests in the project would be overly conservative and conceptually unclear. The families and counts are consolidated in Study 4.

Specification robustness covers Newey-West lag lengths of 0, 3, 6 and 12 months; ridge penalties of 0, 0.1, 1, 10, 50, 100, 500 and 1000; six feature sets (all seven features, six factors without RV12, the traditional three factors, RV12 alone, MktRF alone, momentum alone); and six training-window configurations (expanding with minimum 60, 120 or 240 months, and rolling windows of 60, 120 or 240 months). The forecast placebo test permutes the target series while leaving features fixed, reruns the full expanding and rolling walk-forward pipelines on each of 199 permutations (seed 20260501), and compares the actual OOS R-squared with the permutation distribution using a one-sided exceedance p-value. All checks are summarised in a verdict table with explicit criteria and honest labels `supported`, `not_supported` or `fragile`.

**Table 4.** Prespecified design choices and parameters used across the four studies. Choices were fixed before inspecting the out-of-sample evaluation results; robustness to alternative choices is reported in Study 4.

| Design element | Prespecified choice |
| --- | --- |
| Sample | 760 months, 1963-07-31 to 2026-10-31; 25 value-weighted size/BM portfolios |
| Core models | CAPM (MktRF); FF3 (+SMB, HML); FF5 (+RMW, CMA); momentum extension in forecasting |
| Main inference | OLS with Newey-West HAC, Bartlett kernel, automatic lag L = floor(4(n/100)^(2/9)) = 6; t(n-k) p-values |
| Residual diagnostics | Durbin-Watson; Breusch-Godfrey LM(6); ARCH LM(6); Jarque-Bera; skewness; excess kurtosis |
| Multiple testing | Bonferroni and Benjamini-Hochberg within pre-declared families |
| Stability windows | Rolling 60 months and expanding with minimum 60 months, indexed at window end |
| Known breaks | Chow tests for FF3 and FF5 at 1973-12, 1990-01, 2007-08 and 2020-03 |
| Unknown break | FF5 sup-F over central 70% of sample, Rademacher wild bootstrap, 999 replications, seed 20260226 |
| Regimes | RV12 lagged vs expanding median (min 24); VIX_last lagged 1 month vs expanding median (min 12); interaction regression with HAC(6) |
| Forecast target | Next-month MktRF; 748-row panel; 628 forecasts from 1974-07 to 2026-10 |
| Forecast features | MktRF, SMB, HML, RMW, CMA, Mom at origin month plus trailing 12-month realised volatility (RV12) |
| Forecast models | Historical mean; OLS; ridge with pre-specified lambda = 10 and training-only standardisation |
| Validation | Expanding window and rolling 120-month window; initial training 120 months; strictly chronological |
| Bootstrap | Moving-block, block lengths 6/12/24, 499 replications, base seed 20260415 |
| Placebo | 199 target permutations, seed 20260501, full expanding and rolling pipelines |

# 5. Study 1: Factor model comparison

Study 1 estimates the CAPM, FF3 and FF5 regressions for each of the 25 portfolios over the full 760-month sample. Every regression includes an intercept, uses Newey-West HAC standard errors with the automatic lag L = 6, and is accompanied by residual diagnostics and the portfolio-level alpha tests needed for multiple-testing corrections. The GRS test is computed for each model across all 25 portfolios. The central question is not only how much return variation the factors explain, but whether the remaining pricing errors are economically large or statistically distinguishable from zero.

## 5.1 Explanatory power and pricing errors

Explanatory power increases monotonically from the CAPM to FF5. The mean adjusted R² is 0.732 for CAPM, 0.910 for FF3 and 0.915 for FF5. The market factor alone already explains a large share of monthly portfolio variation, but adding size and value raises the mean adjusted R² by 0.178 and reduces the average absolute alpha substantially. The incremental gain from FF3 to FF5 is much smaller in R² terms (0.005) and, importantly, does not translate into a lower average absolute pricing error.

**Table 5.** Factor model comparison across 25 portfolios, 760 months. K is the number of factors. Alphas are annualised percentage points. Raw sig., BH sig. and Bonf. sig. count portfolios whose alpha is significant at 5% before correction, after Benjamini-Hochberg within model, and after Bonferroni within model, respectively.

| Model | K | Mean adj. R² | Median adj. R² | Mean |alpha| (pp) | Median |alpha| (pp) | Max |alpha| (pp) | Raw sig. | BH sig. | Bonf. sig. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CAPM | 1 | 0.732 | 0.743 | 2.33 | 2.28 | 6.30 | 9 | 0 | 0 |
| FF3 | 3 | 0.910 | 0.919 | 1.07 | 0.73 | 5.27 | 6 | 5 | 5 |
| FF5 | 5 | 0.915 | 0.924 | 1.09 | 0.82 | 3.27 | 7 | 5 | 3 |

Pricing errors follow a different pattern from explanatory power. The mean absolute alpha falls from 2.33 pp for the CAPM to 1.07 pp for FF3, but rises slightly to 1.09 pp for FF5. The median absolute alpha shows the same non-monotonicity: 0.73 pp for FF3 versus 0.82 pp for FF5. The largest FF5 pricing error in absolute value is 3.27 pp, compared with 5.27 pp for FF3 and 6.30 pp for CAPM. In this sample, therefore, the profitability and investment factors improve the fit and reduce the very large CAPM mispricings, but they do not uniformly shrink the remaining alphas relative to the three-factor model. This is an honest negative result for the claim that FF5 dominates FF3 on pricing errors.

The count of individually significant alphas tells a similar story. At the 5% raw level, 9 CAPM alphas, 6 FF3 alphas and 7 FF5 alphas are significant. After Benjamini-Hochberg correction these fall to 0, 5 and 5 respectively, and after Bonferroni to 0, 5 and 3. The CAPM's nine raw rejections disappear entirely under both corrections, which is the expected outcome when many small p-values are tested. For FF3 and FF5 a handful of portfolios survive, indicating genuine pricing errors for specific corners of the size and book-to-market grid rather than a market-wide failure.

![Figure 1. Factor model comparison. Left: mean and median annualised absolute alpha by model. Centre: mean adjusted R² by model. Right: FF5 alpha estimates with 95% Newey-West HAC confidence intervals for all 25 portfolios. The extra factors raise explanatory power, but the mean absolute pricing error does not fall monotonically from FF3 to FF5.](../figures/study01_model_comparison.png)

**Figure 1.** Factor model comparison. Left: mean and median annualised absolute alpha by model. Centre: mean adjusted R² by model. Right: FF5 alpha estimates with 95% Newey-West HAC confidence intervals for all 25 portfolios. The extra factors raise explanatory power, but the mean absolute pricing error does not fall monotonically from FF3 to FF5.

The GRS test rejects the joint null of zero alphas for every model: CAPM F = 4.27 (p = 3.81e-11), FF3 F = 3.76 (p = 3.05e-09) and FF5 F = 3.31 (p = 1.29e-07). The GRS statistic declines as factors are added, so the additional factors absorb part of the common mispricing, but the test statistic remains far in the tail. Because GRS assumes normal homoskedastic residuals and the diagnostics below reject both assumptions, the test should be read as strong evidence under ideal conditions rather than as a definitive finite-sample p-value. The HAC tests and bootstrap intervals in Study 4 do not depend on normality.

**Table 6.** Joint GRS tests and residual diagnostics across the 25 portfolios. BG reject, ARCH reject and JB reject are the shares of portfolios whose Breusch-Godfrey (six lags), Engle ARCH (six lags) and Jarque-Bera tests reject at 5%. GRS degrees of freedom are (N, T - N - K).

| Model | GRS F | GRS p-value | df1, df2 | Median BG p | BG reject | ARCH reject | JB reject |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CAPM | 4.27 | 3.81e-11 | 25, 734 | 0.129 | 44.0% | 96.0% | 100.0% |
| FF3 | 3.76 | 3.05e-09 | 25, 732 | 0.250 | 24.0% | 100.0% | 100.0% |
| FF5 | 3.31 | 1.29e-07 | 25, 730 | 0.217 | 16.0% | 100.0% | 100.0% |

Residual diagnostics explain why robust inference matters. Jarque-Bera rejects normality for 100% of FF5 regressions, reflecting fat tails and skewness in monthly portfolio returns. Engle's ARCH test rejects constant residual variance for 100% of FF5 regressions and 96% of CAPM regressions, so volatility clustering is pervasive. The Breusch-Godfrey test rejects at 5% for 44% of CAPM regressions, 24% of FF3 regressions and 16% of FF5 regressions; the median p-value rises as factors are added. The main reason for reporting HAC standard errors is therefore the ARCH and fat-tail evidence, while the residual autocorrelation evidence is moderate for multi-factor models and stronger for the CAPM.

## 5.2 Which portfolios have significant alphas?

**Table 7.** FF5 portfolios whose alpha survives Benjamini-Hochberg correction at 5% within the FF5 family. Confidence intervals are Newey-West HAC 95% intervals expressed in annualised percentage points. These five portfolios drive the rejections of the individual alpha tests.

| Portfolio | Alpha (pp p.a.) | HAC t | Raw p | BH q | Bonf. p | 95% HAC CI (pp p.a.) | Adj. R² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMALL LoBM | -3.27 | -3.69 | 2.43e-04 | 0.006 | 0.006 | [-5.01, -1.53] | 0.920 |
| ME5 BM4 | -2.88 | -3.31 | 9.92e-04 | 0.010 | 0.025 | [-4.58, -1.17] | 0.885 |
| BIG LoBM | 1.51 | 3.06 | 0.002 | 0.014 | 0.057 | [0.54, 2.48] | 0.953 |
| SMALL HiBM | 2.01 | 2.88 | 0.004 | 0.020 | 0.101 | [0.64, 3.38] | 0.904 |
| ME1 BM4 | 2.08 | 3.24 | 0.001 | 0.010 | 0.031 | [0.82, 3.34] | 0.950 |

The five BH-significant FF5 alphas sit at the corners of the grid and have mixed signs. Two are negative: the small low-book-to-market portfolio (-3.27 percentage points per year) and the large value portfolio ME5 BM4 (-2.88). Three are positive: the big growth portfolio (1.51), the small high-book-to-market portfolio (2.01) and the small value portfolio ME1 BM4 (2.08). A negative alpha for small growth stocks is consistent with the known difficulty that standard factors have in pricing low-profitability or distressed small firms, while positive alphas for small value stocks and the big growth corner suggest that the linear factor structure does not capture all characteristic-related return differences. The economic magnitudes are non-trivial (roughly 1.5 to 3.3 percentage points per year in absolute value), but the joint GRS rejection and the surviving alphas should not be over-interpreted: they refer to academic value-weighted portfolios, not to implementable trading strategies after costs.

The alpha of the small low-book-to-market portfolio is the most precisely estimated individual pricing error in FF5, with a HAC t-statistic of -3.69 and a bootstrap interval in Study 4 that also excludes zero. Appendix and companion tables in `results/tables/study01_alpha_tests.csv` list all 75 portfolio-model alphas with raw p-values and adjusted q-values.

![Figure 2. Adjusted R² across the 5x5 size and book-to-market grid for CAPM, FF3 and FF5. Rows are size quintiles from small to big; columns are book-to-market quintiles from low to high. The largest gains from multi-factor models occur in the small and extreme-value portfolios.](../figures/study01_adj_r2_heatmaps.png)

**Figure 2.** Adjusted R² across the 5x5 size and book-to-market grid for CAPM, FF3 and FF5. Rows are size quintiles from small to big; columns are book-to-market quintiles from low to high. The largest gains from multi-factor models occur in the small and extreme-value portfolios.

## 5.3 Factor loadings and economic interpretation

**Table 8.** FF5 factor loadings across the 25 portfolios. Positive, Signif. +, Signif. - and Signif. any are percentages of portfolios; significance is at the 5% HAC level. Market betas cluster near one, while size and value loadings spread widely across the grid.

| Factor | Mean beta | Median beta | SD beta | Positive | Signif. + | Signif. - | Signif. any | Mean t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MktRF | 1.015 | 1.013 | 0.062 | 100% | 100% | 0% | 100% | 55.3 |
| SMB | 0.555 | 0.625 | 0.467 | 80% | 80% | 20% | 100% | 18.1 |
| HML | 0.218 | 0.272 | 0.415 | 72% | 60% | 24% | 84% | 4.4 |
| RMW | 0.001 | 0.056 | 0.189 | 60% | 44% | 24% | 68% | 0.3 |
| CMA | -0.000 | 0.026 | 0.129 | 56% | 12% | 16% | 28% | 0.0 |

Market betas average 1.015 with a modest standard deviation of 0.062, and all 25 are positive and significant. The size loading averages 0.555 with a standard deviation of 0.467 and is positive for 80% of portfolios, reflecting the small-cap tilt of the small size quintiles. The value loading averages 0.218 and is positive for 72% of portfolios. In contrast, the profitability and investment loadings are small on average (RMW mean beta 0.001, CMA mean beta -0.000) and significant for only 68% and 28% of portfolios. Their contribution comes from dispersion across the grid rather than from a common exposure. Since these loadings are estimated over the full sample, they are averages over potentially different regimes; Study 2 shows how much they move over time.

![Figure 3. Factor exposures across the 25 test assets. Left: distribution of FF5 loadings on each factor across portfolios. Right: empirical distribution of market betas from the CAPM with and without multi-factor controls. Market betas are tightly estimated and concentrated near one.](../figures/study01_factor_loadings.png)

**Figure 3.** Factor exposures across the 25 test assets. Left: distribution of FF5 loadings on each factor across portfolios. Right: empirical distribution of market betas from the CAPM with and without multi-factor controls. Market betas are tightly estimated and concentrated near one.

Taken together, Study 1 gives a nuanced answer to RQ1. Multi-factor models capture far more of the cross-sectional return variation than the CAPM, and the GRS test rejects all models. FF3 and FF5 leave a small number of economically meaningful alphas, mostly at the corners of the size and book-to-market grid. FF5 improves explanatory power only marginally over FF3 and does not reduce mean or median absolute alpha in this sample. The statistical evidence of mispricing is therefore concentrated rather than pervasive, and the next question is whether the exposures that produce these alphas are stable enough to support a single full-sample interpretation.

# 6. Study 2: Stability of factor exposures

Study 2 asks whether the factor exposures estimated in Study 1 are stable through time. Instability can take several forms: gradual drift in loadings, abrupt breaks at crisis dates, different average parameters in different subperiods, or different exposures in high- and low-volatility states. Each form is examined with a separate tool, because no single test captures all of them. The rolling and expanding regressions use the same FF5 specification and HAC inference as before, now re-estimated on 60-month windows or on expanding samples with a minimum of 60 months.

## 6.1 Time-varying coefficient paths

**Table 9.** Stability of FF5 coefficients across 25 portfolios: rolling 60-month windows and expanding windows, each with 701 windows per coefficient. Mean SD and mean range summarise path variation. Sign flip is the share of windows whose sign differs from the full-sample coefficient. Coverage is the share of windows whose 95% confidence interval contains the full-sample coefficient; means and minima are taken across the 25 portfolios.

| Window | Term | Mean SD | Median SD | Mean range | Mean sign flip | Max sign flip | Mean coverage | Min coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rolling 60m | Alpha | 0.002 | 0.002 | 0.012 | 42.3% | 64.2% | 92.9% | 81.9% |
| Rolling 60m | MktRF | 0.074 | 0.071 | 0.381 | 0.0% | 0.0% | 85.5% | 67.9% |
| Rolling 60m | SMB | 0.118 | 0.112 | 0.575 | 2.6% | 29.2% | 79.5% | 61.9% |
| Rolling 60m | HML | 0.178 | 0.182 | 0.926 | 10.7% | 50.2% | 77.2% | 56.5% |
| Rolling 60m | RMW | 0.188 | 0.188 | 0.971 | 35.9% | 80.2% | 79.9% | 51.2% |
| Rolling 60m | CMA | 0.203 | 0.183 | 1.023 | 40.6% | 67.5% | 86.0% | 75.6% |
| Expanding | Alpha | 0.001 | 0.001 | 0.003 | 35.3% | 99.0% | 90.5% | 54.4% |
| Expanding | MktRF | 0.023 | 0.023 | 0.138 | 0.0% | 0.0% | 89.4% | 51.8% |
| Expanding | SMB | 0.036 | 0.032 | 0.162 | 0.9% | 21.4% | 74.1% | 30.5% |
| Expanding | HML | 0.064 | 0.063 | 0.349 | 6.6% | 54.2% | 78.7% | 41.2% |
| Expanding | RMW | 0.109 | 0.092 | 0.442 | 29.8% | 94.6% | 65.6% | 31.0% |
| Expanding | CMA | 0.062 | 0.057 | 0.298 | 18.6% | 72.5% | 91.4% | 64.6% |

The rolling paths show substantial movement, especially in the characteristic factors. The average within-portfolio standard deviation of the rolling market beta is 0.074; for SMB it is 0.118, for HML 0.178, for RMW 0.188 and for CMA 0.203. The mean range (maximum minus minimum over the 701 windows) reaches 0.93 for HML, 0.97 for RMW and 1.02 for CMA, compared with 0.38 for the market beta. Sign reversals are rare for the market factor (mean share 0.0%) but common for RMW (mean 35.9%) and CMA (mean 40.6%), where loadings for several portfolios switch between positive and negative territory.

The coverage metric confirms that the full-sample estimate is often not representative of individual windows. For the rolling specification, the share of windows whose pointwise 95% confidence interval contains the full-sample coefficient averages 92.9% for alpha, 85.5% for MktRF, 79.5% for SMB, 77.2% for HML, 79.9% for RMW and 86.0% for CMA. Only the alpha coverage exceeds 90%; every factor loading has average coverage below 90%, and the worst portfolio-coefficient combinations fall below 51%. The expanding paths are smoother because old observations remain in the sample, but they still show coverage of only 74.1% for SMB, 78.7% for HML and 65.6% for RMW. This is descriptive evidence of time variation rather than a formal test, but it makes clear why a single full-sample beta can be misleading.

![Figure 4. Rolling 60-month market betas with pointwise 95% confidence bands for selected portfolios (top and middle panels) and the CAPM market beta (bottom panel). Betas are tightly estimated at each point in time, yet their level drifts over the sample.](../figures/study02_rolling_market_beta.png)

**Figure 4.** Rolling 60-month market betas with pointwise 95% confidence bands for selected portfolios (top and middle panels) and the CAPM market beta (bottom panel). Betas are tightly estimated at each point in time, yet their level drifts over the sample.

![Figure 5. Left: share of windows whose 95% confidence interval covers the full-sample coefficient, by term, for rolling and expanding windows. Alpha has the highest coverage; the characteristic factors have the lowest. Right: heat map of the range of rolling market betas across the 5x5 size and book-to-market grid.](../figures/study02_stability_metrics.png)

**Figure 5.** Left: share of windows whose 95% confidence interval covers the full-sample coefficient, by term, for rolling and expanding windows. Alpha has the highest coverage; the characteristic factors have the lowest. Right: heat map of the range of rolling market betas across the 5x5 size and book-to-market grid.

## 6.2 Known-date and unknown-date structural breaks

**Table 10.** Chow tests for known break dates on FF3 and FF5 regressions across 25 portfolios. Columns Raw, BH and Bonf. count rejections at 5% out of 25 portfolios before correction, after Benjamini-Hochberg within the model-event family, and after Bonferroni within that family.

| Model | Event | Break date | Mean F | Raw 5% | BH 5% | Bonf. 5% | Min p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FF3 | Post-1973 oil shock | 1973-12-31 | 2.29 | 10 | 4 | 1 | 0.001 |
| FF3 | Start of 1990s | 1990-01-31 | 4.59 | 22 | 22 | 10 | 1.99e-10 |
| FF3 | Global financial crisis | 2007-08-31 | 5.65 | 19 | 19 | 17 | 2.30e-10 |
| FF3 | COVID-19 shock | 2020-03-31 | 5.40 | 21 | 21 | 16 | 7.67e-10 |
| FF5 | Post-1973 oil shock | 1973-12-31 | 2.44 | 14 | 9 | 6 | 3.06e-05 |
| FF5 | Start of 1990s | 1990-01-31 | 4.08 | 22 | 22 | 11 | 9.18e-11 |
| FF5 | Global financial crisis | 2007-08-31 | 5.93 | 20 | 20 | 18 | 1.36e-18 |
| FF5 | COVID-19 shock | 2020-03-31 | 5.88 | 22 | 22 | 18 | 7.32e-14 |

Known-date breaks are strongly supported at the three later dates. For FF5, the Chow test rejects parameter constancy at 5% for 22/25 portfolios around January 1990, 20/25 around August 2007 and 22/25 around March 2020; Benjamini-Hochberg counts are 22, 20 and 22. Even the stricter Bonferroni correction leaves 18 and 18 rejections. The earlier December 1973 break is weaker: 14/25 raw, 9/25 after BH and 6/25 after Bonferroni. The FF3 pattern is similar, with slightly fewer rejections at the oil shock and about 19-22 per 25 at the later dates. These rejections may reflect changes in factor variances and covariances as well as changes in pricing relationships; the Chow test is a test of full coefficient stability, including the intercept.

Because known-date tests can miss breaks that occur between the chosen dates, the sup-F test searches over all candidate split points in the central 70% of the sample. For FF5, the median sup-F statistic is 8.63, and the median estimated break date is 2001-07-31. The test rejects at 5% for 20/25 portfolios raw and after Benjamini-Hochberg correction, and for 15/25 after Bonferroni. The most frequently selected break dates cluster in the early 2000s: 2001-07-31 (3 portfolios), 2001-06-30 (2 portfolios), 2001-04-30 (2 portfolios), 1998-09-30 (2 portfolios). That clustering is informative, but the argmax date has wide sampling uncertainty and should not be given a structural economic interpretation. The wild bootstrap p-values are also limited to multiples of 1/1000 because 999 draws are used.

**Table 11.** Unknown-break sup-F test for FF5 across 25 portfolios, with Rademacher wild bootstrap (999 replications, seed 20260226) and 15% trimming at each end.

| Model | Portfolios | Raw 5% | BH 5% | Bonf. 5% | Median sup-F | Median break | Bootstrap reps | Trim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FF5 | 25 | 20 | 20 | 15 | 8.63 | 2001-07-31 | 999 | 0.15 |

## 6.3 Subsample comparisons

**Table 12.** Subsample factor regressions by model and subperiod. Alphas are annualised percentage points. Raw sig. counts portfolios with 5% HAC-significant alpha within the subperiod (uncorrected). Subperiods cover 354, 204 and 202 months respectively.

| Subperiod | Model | Months | Mean alpha | Mean |alpha| | Median |alpha| | Max |alpha| | Raw sig. | Mean adj. R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1963-07 to 1992-12 | CAPM | 354 | 2.49 | 3.32 | 2.67 | 7.07 | 11 | 0.788 |
| 1963-07 to 1992-12 | FF3 | 354 | -0.02 | 1.18 | 0.85 | 4.84 | 4 | 0.933 |
| 1963-07 to 1992-12 | FF5 | 354 | 0.29 | 1.01 | 0.92 | 2.91 | 3 | 0.934 |
| 1993-01 to 2009-12 | CAPM | 204 | 2.35 | 3.65 | 3.29 | 8.22 | 2 | 0.661 |
| 1993-01 to 2009-12 | FF3 | 204 | -0.20 | 1.76 | 1.14 | 7.14 | 5 | 0.887 |
| 1993-01 to 2009-12 | FF5 | 204 | -0.47 | 2.08 | 1.47 | 6.15 | 4 | 0.897 |
| 2010-01 to 2026-10 | CAPM | 202 | -2.22 | 2.70 | 2.27 | 9.21 | 2 | 0.724 |
| 2010-01 to 2026-10 | FF3 | 202 | 0.33 | 1.18 | 0.98 | 5.10 | 1 | 0.907 |
| 2010-01 to 2026-10 | FF5 | 202 | 0.45 | 1.29 | 1.20 | 4.43 | 2 | 0.915 |

The subperiod results reveal that the full-sample averages hide substantial variation. For FF5, the mean absolute alpha is 1.01 pp in 1963-07 to 1992-12, rises to 2.08 pp in 1993-01 to 2009-12, and falls to 1.29 pp in 2010-01 to 2026-10. Mean adjusted R² moves from 0.934 to 0.897 and 0.915. The 1993-2009 period, which includes the technology bubble, the 2001 recession and the global financial crisis, has the largest average pricing errors for FF5, while the most recent period returns to smaller average alphas but still has lower R² than the first subperiod. For the CAPM, mean absolute alpha is high in every subperiod, and in the most recent period the mean alpha itself is negative (-2.22 pp), reflecting the weak performance of the simple market model in explaining the cross-section during the 2010s and 2020s.

Loadings also shift across subperiods. For FF5, the mean SMB loading moves from 0.538 in the first subperiod to 0.530 in the second and 0.651 in the third. The mean HML loading is 0.161, 0.234 and 0.193. The RMW loading is small on average in the first subperiod (-0.062), turns positive in the second (0.026) and negative again in the third (-0.068). These shifts are large relative to the precision of the full-sample estimates and reinforce the rolling-window evidence that a single beta is an average over changing relationships.

![Figure 6. Subsample stability. Left: mean annualised absolute alpha by subperiod and model. Centre: mean adjusted R² by subperiod. Right: scatter of FF5 market betas in the first subperiod (1963-1992) against the most recent subperiod (2010-2026), showing shifts away from the 45-degree line.](../figures/study02_subsample_comparison.png)

**Figure 6.** Subsample stability. Left: mean annualised absolute alpha by subperiod and model. Centre: mean adjusted R² by subperiod. Right: scatter of FF5 market betas in the first subperiod (1963-1992) against the most recent subperiod (2010-2026), showing shifts away from the 45-degree line.

## 6.4 Causally defined volatility regimes

**Table 13.** Causal volatility regimes for the market factor. The trailing RV12 classification uses the previous month's 12-month realised volatility relative to its expanding median (minimum 24 months). The VIX classification uses last month's final daily VIX close relative to its expanding median (minimum 12 months). Both regimes are statistical states, not structural economic regimes.

| Classification | Regime | Months | Mean MktRF (% p.a.) | Volatility (% p.a.) | First month | Last month |
| --- | --- | --- | --- | --- | --- | --- |
| Trailing RV12 (lagged) | Low | 313 | 4.11 | 12.88 | 1971-07-31 | 2026-10-31 |
| Trailing RV12 (lagged) | High | 412 | 9.47 | 17.54 | 1966-06-30 | 2024-09-30 |
| Lagged VIX last | Low | 240 | 8.04 | 9.75 | 1991-02-28 | 2026-10-31 |
| Lagged VIX last | High | 190 | 11.30 | 19.84 | 1991-01-31 | 2026-04-30 |

The two causal classifications overlap only partially. The trailing-volatility definition classifies 313 months as low volatility and 412 as high; mean market excess returns are 9.47% per year in high-volatility months versus 4.11% in low-volatility months, a counter-cyclical pattern in which high-volatility states have higher average realised returns and much higher volatility. The lagged VIX classification covers only the period from 1991 because of the VIX availability and warm-up: 240 low months and 190 high months, with mean returns of 8.04% and 11.30% respectively. Crossing the two classifications over the common post-1991 period shows that 169 months are low by both measures, 134 are high by both, and a substantial number disagree. The choice of volatility proxy therefore matters.

Descriptively, NBER recession months are more frequent in the high trailing-volatility state (69 of 412 months, 16.7%) than in the low state (16 of 313 months, 5.1%). That association is far from one-to-one: most high-volatility months are not recessions, and many recessions begin while the lagged volatility state is still low. The NBER indicator is never used to define a regime, because it is published with a delay and is not available in real time; it serves only as an external descriptive benchmark. This distinction matters for the interpretation of the regime results: a high trailing-volatility state is a statistical statement about recent return dispersion, not evidence that the economy is in a structural regime such as a recession or a financial crisis.

![Figure 7. Causal volatility regimes. Top: monthly U.S. market excess return with points coloured by the trailing-realised-volatility state, which uses only information available before the month begins. Bottom: VIX level and the alternative lagged-VIX volatility state over the post-1990 sample.](../figures/study02_regime_timeline.png)

**Figure 7.** Causal volatility regimes. Top: monthly U.S. market excess return with points coloured by the trailing-realised-volatility state, which uses only information available before the month begins. Bottom: VIX level and the alternative lagged-VIX volatility state over the post-1990 sample.

**Table 14.** FF5 exposure differences between high- and low-volatility months tested with interaction regressions and HAC(6) standard errors across 25 portfolios. Columns Raw, BH term and Bonf. term count rejections at 5% out of 25 portfolios within each term family; BH all 150 applies Benjamini-Hochberg across all 150 portfolio-term tests for that regime definition.

| Regime | Term | Low coef | High coef | Mean diff. | Raw | BH term | Bonf. term | BH all 150 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RV12 | Alpha | -0.000 | 0.000 | 0.000 | 1 | 0 | 0 | 0 |
| RV12 | MktRF | 1.022 | 1.009 | -0.013 | 1 | 0 | 0 | 0 |
| RV12 | SMB | 0.577 | 0.545 | -0.032 | 11 | 8 | 4 | 0 |
| RV12 | HML | 0.169 | 0.240 | 0.071 | 4 | 0 | 0 | 0 |
| RV12 | RMW | -0.020 | 0.003 | 0.023 | 4 | 0 | 0 | 0 |
| RV12 | CMA | 0.043 | -0.022 | -0.065 | 3 | 0 | 0 | 0 |
| VIX | Alpha | 0.000 | 0.000 | 0.000 | 1 | 0 | 0 | 0 |
| VIX | MktRF | 1.005 | 1.002 | -0.003 | 0 | 0 | 0 | 0 |
| VIX | SMB | 0.587 | 0.545 | -0.042 | 2 | 0 | 0 | 0 |
| VIX | HML | 0.199 | 0.264 | 0.064 | 3 | 2 | 0 | 0 |
| VIX | RMW | -0.053 | -0.005 | 0.048 | 5 | 1 | 1 | 0 |
| VIX | CMA | 0.023 | -0.018 | -0.041 | 3 | 1 | 1 | 0 |

The interaction tests show only limited evidence that volatility states shift factor exposures. For the trailing-realised-volatility definition, the largest difference-family is SMB: the mean high-minus-low difference in SMB loading is -0.032, with 11/25 raw rejections, 8/25 after BH within the SMB family and 4/25 after Bonferroni. HML and RMW have 4 raw rejections each but zero after BH within term; CMA has 3 raw and zero after BH. The market beta and alpha differences are essentially zero. For the lagged-VIX definition the strongest term family is RMW, with 1/25 BH rejections within term, and HML has 2/25; neither survives correction across all 150 tests. In total, 24 of 150 RV interaction tests reject raw and 14 of 150 VIX interaction tests reject raw, but zero survive BH across the respective 150-test families (0 RV and 0 VIX). The data therefore do not support a robust claim that factor exposures differ systematically between volatility states; the SMB evidence is suggestive and specification-dependent, consistent with the view that size loadings are the least stable part of the model.

RQ2 receives a qualified answer. Coefficient paths move, sign reversals occur in profitability and investment loadings, subsample estimates differ materially, and both known-date and unknown-date break tests reject full-sample stability for most portfolios. At the same time, the regime analysis warns against equating statistical volatility states with structural economic regimes: exposure differences across volatility states are weak after multiple-testing control, and the two volatility definitions agree only partially. The next study asks whether this instability and factor information still permit useful out-of-sample return forecasts.

# 7. Study 3: Out-of-sample return predictability

Study 3 turns from explanation to prediction. The target is the next month's market excess return MktRF. The predictors available at the end of month m are the six factor returns observed during month m (MktRF, SMB, HML, RMW, CMA and momentum) and RV12_m, the standard deviation of monthly market excess returns over the trailing 12 months. Including the current market return allows for short-horizon reversal or momentum; the other factors capture characteristic-related comovement; RV12 captures the level of recent volatility. The historical-mean benchmark uses the same training window and simply forecasts the mean target observed in that window. Two training schemes are compared: an expanding window with an initial training period of 120 months and a rolling window of 120 months. In both, the training set for target month m+1 contains only origin months up to m whose targets are already realised, and every feature transformation is computed from that training set only.

## 7.1 Forecast panel and in-sample descriptive evidence

**Table 15.** Forecast panel descriptive statistics, 748 monthly origin months from July 1964 to September 2026. The target is next-month MktRF. Correlation, univariate slope and in-sample R² are full-panel descriptive statistics and are not used for model selection; all out-of-sample forecasts use strictly earlier observations.

| Variable | Mean | SD | Corr. next MktRF | Univariate slope | In-sample R² |
| --- | --- | --- | --- | --- | --- |
| MktRF | 0.0059 | 0.0448 | 0.042 | 0.042 | 0.18% |
| SMB | 0.0019 | 0.0304 | 0.046 | 0.068 | 0.21% |
| HML | 0.0028 | 0.0298 | -0.065 | -0.098 | 0.43% |
| RMW | 0.0024 | 0.0231 | -0.050 | -0.096 | 0.25% |
| CMA | 0.0025 | 0.0208 | -0.084 | -0.180 | 0.70% |
| Mom | 0.0060 | 0.0424 | -0.018 | -0.019 | 0.03% |
| RV12 | 0.0417 | 0.0159 | 0.094 | 0.264 | 0.88% |
| target_MktRF_next_month | 0.0059 | 0.0448 | 1.000 | n/a | 100.00% |

The full-panel descriptive statistics already hint at how weak the signal is. The historical mean target return is 0.59% per month with a standard deviation of 4.48%. The strongest single predictor is trailing realised volatility, with a correlation of 0.094 with next month's market return and an in-sample univariate R² of 0.88%; the current market return has a correlation of 0.042, and CMA has the strongest negative correlation (-0.084). These in-sample associations are tiny, and they are computed over the full panel, so they are an upper bound rather than evidence of forecastability. The out-of-sample test is the relevant one.

## 7.2 Out-of-sample evaluation

**Table 16.** Out-of-sample forecast evaluation for next-month MktRF, 628 target months from July 1974 to October 2026. OOS R² is relative to the historical-mean benchmark within each scheme; negative values mean the model has higher squared error than the benchmark. Diebold-Mariano statistics use squared loss and HAC variance with six lags; positive values indicate the model has higher loss than the benchmark.

| Scheme | Model | n | MSE | MAE | OOS R² | DM stat (sq.) | DM p (sq.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Expanding | Historical mean | 628 | 0.002100 | 0.0349 | 0.00% (benchmark) | n/a | n/a |
| Expanding | OLS | 628 | 0.002136 | 0.0354 | -1.72% | 1.18 | 0.239 |
| Expanding | Ridge (alpha=10) | 628 | 0.002130 | 0.0354 | -1.46% | 1.07 | 0.284 |
| Rolling 120m | Historical mean | 628 | 0.002108 | 0.0347 | 0.00% (benchmark) | n/a | n/a |
| Rolling 120m | OLS | 628 | 0.002307 | 0.0363 | -9.46% | 3.32 | 8.88e-04 |
| Rolling 120m | Ridge (alpha=10) | 628 | 0.002257 | 0.0359 | -7.05% | 2.97 | 0.003 |

All primary OLS and ridge specifications have negative out-of-sample R². The expanding OLS model loses 1.72% in OOS R² terms (MSE 0.002136 versus benchmark 0.002100), and the expanding ridge model loses 1.46%. The rolling specifications are much worse: rolling OLS has OOS R² of -9.46% and rolling ridge -7.05%. The best primary specification is Ridge (alpha=10) with expanding windows at -1.46%, still below the historical mean; the worst is OLS with rolling 120m windows at -9.46%.

![Figure 8. Out-of-sample forecast performance. Left: OOS R² relative to the historical-mean benchmark for each scheme and model. Right: trailing 60-month OOS R² through the evaluation sample. Every primary OLS and ridge specification stays below zero, and the rolling-window models are persistently worse than the expanding ones.](../figures/study03_oos_r2.png)

**Figure 8.** Out-of-sample forecast performance. Left: OOS R² relative to the historical-mean benchmark for each scheme and model. Right: trailing 60-month OOS R² through the evaluation sample. Every primary OLS and ridge specification stays below zero, and the rolling-window models are persistently worse than the expanding ones.

The Diebold-Mariano tests reinforce the same conclusion from a different angle. For the expanding OLS model the squared-loss statistic is 1.18 with p-value 0.239; for expanding ridge it is 1.07 (p = 0.284). These tests do not reject equal squared-error loss, which reflects the low power of forecast comparison tests over 628 months when the true difference in expected loss is small; it would be wrong to describe the expanding models as significantly worse than the benchmark, but there is no evidence that they are better. For the rolling models the statistics are larger: rolling OLS has a squared-loss statistic of 3.32 (p = 8.88e-04) and rolling ridge 2.97 (p = 0.003). Here the test rejects equal loss in favour of the historical mean: discarding older observations in this low-signal environment mostly adds estimation noise from short training windows. Absolute-loss tests tell the same story with slightly smaller statistics.

![Figure 9. Cumulative squared-error difference between the historical-mean benchmark and each forecasting model. Positive values mean the model has accumulated lower squared error than the benchmark. The curves hover around zero and fall during periods of market stress, showing that any early advantage is eroded rather than sustained.](../figures/study03_cumulative_loss_difference.png)

**Figure 9.** Cumulative squared-error difference between the historical-mean benchmark and each forecasting model. Positive values mean the model has accumulated lower squared error than the benchmark. The curves hover around zero and fall during periods of market stress, showing that any early advantage is eroded rather than sustained.

## 7.3 Subperiod and stability diagnostics

**Table 17.** Forecast evaluation by non-overlapping subperiod: July 1974 to December 1990 (198 months), January 1991 to December 2007 (204 months) and January 2008 to October 2026 (226 months). OOS R² is computed against the historical-mean benchmark within each subperiod and scheme.

| Subperiod | Scheme | Model | n | MSE | MAE | OOS R² |
| --- | --- | --- | --- | --- | --- | --- |
| 1974-07 to 1990-12 | Expanding | Historical mean | 198 | 0.002540 | 0.0380 | 0.00% |
| 1974-07 to 1990-12 | Expanding | OLS | 198 | 0.002549 | 0.0378 | -0.34% |
| 1974-07 to 1990-12 | Expanding | Ridge (alpha=10) | 198 | 0.002541 | 0.0377 | -0.03% |
| 1974-07 to 1990-12 | Rolling 120m | Historical mean | 198 | 0.002547 | 0.0380 | 0.00% |
| 1974-07 to 1990-12 | Rolling 120m | OLS | 198 | 0.002642 | 0.0384 | -3.74% |
| 1974-07 to 1990-12 | Rolling 120m | Ridge (alpha=10) | 198 | 0.002607 | 0.0382 | -2.37% |
| 1991-01 to 2007-12 | Expanding | Historical mean | 204 | 0.001596 | 0.0312 | 0.00% |
| 1991-01 to 2007-12 | Expanding | OLS | 204 | 0.001686 | 0.0326 | -5.66% |
| 1991-01 to 2007-12 | Expanding | Ridge (alpha=10) | 204 | 0.001679 | 0.0326 | -5.24% |
| 1991-01 to 2007-12 | Rolling 120m | Historical mean | 204 | 0.001605 | 0.0308 | 0.00% |
| 1991-01 to 2007-12 | Rolling 120m | OLS | 204 | 0.001909 | 0.0333 | -18.97% |
| 1991-01 to 2007-12 | Rolling 120m | Ridge (alpha=10) | 204 | 0.001838 | 0.0327 | -14.53% |
| 2008-01 to 2026-10 | Expanding | Historical mean | 226 | 0.002169 | 0.0356 | 0.00% |
| 2008-01 to 2026-10 | Expanding | OLS | 226 | 0.002180 | 0.0359 | -0.51% |
| 2008-01 to 2026-10 | Expanding | Ridge (alpha=10) | 226 | 0.002178 | 0.0359 | -0.41% |
| 2008-01 to 2026-10 | Rolling 120m | Historical mean | 226 | 0.002178 | 0.0355 | 0.00% |
| 2008-01 to 2026-10 | Rolling 120m | OLS | 226 | 0.002373 | 0.0371 | -9.00% |
| 2008-01 to 2026-10 | Rolling 120m | Ridge (alpha=10) | 226 | 0.002327 | 0.0368 | -6.86% |

Performance is poor in every subperiod. Of the 12 subperiod model-scheme combinations, 12 have negative OOS R². The least negative is Ridge (alpha=10) with expanding windows in 1974-07 to 1990-12 at -0.03%; the most negative is OLS with rolling 120m windows in 1991-01 to 2007-12 at -18.97%. The 1991-2007 period, which contains the technology bust and the global financial crisis, is particularly difficult for the rolling specifications. There is no subperiod in which a model delivers a positive OOS R² of practical relevance. The cumulative-loss figure and the rolling 60-month OOS R² series in the companion figures confirm that the absence of skill is a persistent feature of the sample, not the result of a single episode.

![Figure 10. Recent out-of-sample forecasts (expanding window) against the realised next-month market excess return for OLS and ridge. The models track the historical mean closely and do not anticipate the large moves; the fan of forecast values is far narrower than the realised return series.](../figures/study03_forecasts_recent.png)

**Figure 10.** Recent out-of-sample forecasts (expanding window) against the realised next-month market excess return for OLS and ridge. The models track the historical mean closely and do not anticipate the large moves; the fan of forecast values is far narrower than the realised return series.

RQ3 therefore receives a clear negative answer. Under strict chronological validation with features, scaling and model selection restricted to information available at each origin, neither linear nor ridge regressions on the six factor returns and trailing volatility beat the historical mean for next-month market returns. This is consistent with a long literature documenting the fragility of monthly equity premium predictability. It does not prove that returns are unpredictable; it shows that this pre-specified, leakage-free design does not extract a reliable signal. Study 4 asks whether any reasonable variation of the design changes that conclusion.

# 8. Study 4: Robustness and specification sensitivity

Study 4 subjects the main findings to a fixed battery of sensitivity checks. The checks were chosen before looking at their outcomes and are reported in full, including those that weaken or contradict the primary results. The checks fall into four groups: (i) inference sensitivity for Study 1, covering Newey-West bandwidth, moving-block bootstrap intervals and a consolidated multiple-testing inventory; (ii) robustness of the forecasting result to the ridge penalty, the feature set and the training window; (iii) a permutation placebo test for forecasting skill; and (iv) an explicit verdict table that labels each pre-stated check as supported, fragile or not supported against a written criterion.

## 8.1 Inference sensitivity for factor alphas

**Table 18.** Newey-West lag sensitivity of alpha inference. Each row re-evaluates the 25 portfolio alphas of a model with a different Bartlett lag truncation. Raw, BH and Bonf. count significant alphas at 5% before correction, after Benjamini-Hochberg within model and after Bonferroni within model.

| Model | NW lags | Raw sig. | BH sig. | Bonf. sig. | Mean |t| | Median t |
| --- | --- | --- | --- | --- | --- | --- |
| CAPM | 0 | 11 | 7 | 1 | 1.67 | 1.37 |
| FF3 | 0 | 6 | 5 | 4 | 1.42 | 0.06 |
| FF5 | 0 | 8 | 5 | 4 | 1.48 | -0.34 |
| CAPM | 3 | 10 | 0 | 0 | 1.55 | 1.29 |
| FF3 | 3 | 6 | 5 | 5 | 1.39 | 0.06 |
| FF5 | 3 | 8 | 5 | 4 | 1.47 | -0.33 |
| CAPM | 6 | 9 | 0 | 0 | 1.47 | 1.21 |
| FF3 | 6 | 6 | 5 | 5 | 1.36 | 0.06 |
| FF5 | 6 | 7 | 5 | 3 | 1.45 | -0.33 |
| CAPM | 12 | 8 | 0 | 0 | 1.38 | 1.11 |
| FF3 | 12 | 6 | 5 | 2 | 1.32 | 0.06 |
| FF5 | 12 | 7 | 5 | 2 | 1.42 | -0.34 |

For FF5 and FF3 the significance counts are stable across bandwidths. FF5 has 8 raw and 5 BH-significant alphas at lag zero, 8 and 5 at lag 3, 7 and 5 at lag 6, and 7 and 5 at lag 12. FF3 BH counts are 5 at every lag. The CAPM is fragile: raw rejections fall from 11 at lag zero to 8 at lag 12, and BH rejections fall from 7 to zero once any serial correlation allowance is made. The CAPM alpha results are therefore recorded as fragile. This is exactly what the residual diagnostics predict: CAPM residuals are strongly serially correlated, so ignoring dynamics overstates precision.

![Figure 11. Number of significant alphas (out of 25) as a function of the Newey-West lag truncation for CAPM, FF3 and FF5. FF5 and FF3 counts are flat; CAPM significance collapses as soon as the bandwidth moves away from zero.](../figures/study04_hac_lag_sensitivity.png)

**Figure 11.** Number of significant alphas (out of 25) as a function of the Newey-West lag truncation for CAPM, FF3 and FF5. FF5 and FF3 counts are flat; CAPM significance collapses as soon as the bandwidth moves away from zero.

## 8.2 Moving-block bootstrap and multiple-testing inventory

**Table 19.** Moving-block bootstrap inference for FF5 alphas across 25 portfolios, 499 replications per block length. CI excl. 0 counts percentile 95% intervals that exclude zero. Boot raw, Boot BH and Boot Bonf. count two-sided bootstrap p-values significant at 5% after within-model corrections. Boot SE and HAC SE are mean annualised standard errors in percentage points.

| Block | CI excl. 0 | Boot raw | Boot BH | Boot Bonf. | HAC raw | Boot SE | HAC SE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | 8 | 7 | 5 | 0 | 7 | 0.739 | 0.746 |
| 12 | 6 | 6 | 5 | 0 | 7 | 0.757 | 0.746 |
| 24 | 7 | 6 | 3 | 0 | 7 | 0.769 | 0.746 |

The bootstrap broadly confirms the HAC conclusions. With block length 12, the percentile 95% confidence interval excludes zero for 6 of 25 FF5 alphas; bootstrap p-values are below 5% for 6 portfolios raw and 5 after BH, compared with 7 HAC raw rejections. Mean bootstrap standard errors are 0.757 percentage points versus 0.746 for HAC, so the two methods agree closely on precision. The five BH-significant bootstrap alphas are the small-growth, large-value and extreme-corner portfolios that also survive in the main analysis. No bootstrap alpha survives Bonferroni at these replication counts, reflecting both the modest number of strongly significant alphas and the discreteness of p-values with 499 draws.

![Figure 12. FF5 alpha confidence intervals for all 25 portfolios: Newey-West HAC 95% intervals against moving-block bootstrap percentile intervals (block length 12). The two sets of intervals track each other closely, with the extreme small-growth and large-value portfolios clearly separated from zero.](../figures/study04_bootstrap_alphas.png)

**Figure 12.** FF5 alpha confidence intervals for all 25 portfolios: Newey-West HAC 95% intervals against moving-block bootstrap percentile intervals (block length 12). The two sets of intervals track each other closely, with the extreme small-growth and large-value portfolios clearly separated from zero.

**Table 20.** Consolidated multiple-testing inventory across all four studies. Each row is a pre-declared family of m hypothesis tests with counts of rejections at 5% before correction, after Benjamini-Hochberg and after Bonferroni, and the smallest raw p-value in the family.

| Test family | m | Raw | BH | Bonf. | Min p |
| --- | --- | --- | --- | --- | --- |
| Study 1 CAPM alphas (HAC) | 25 | 9 | 0 | 0 | 0.006 |
| Study 1 FF3 alphas (HAC) | 25 | 6 | 5 | 5 | 4.62e-06 |
| Study 1 FF5 alphas (HAC) | 25 | 7 | 5 | 3 | 2.43e-04 |
| Study 2 Chow FF3: Post-1973 oil shock | 25 | 10 | 4 | 1 | 0.001 |
| Study 2 Chow FF3: Start of 1990s | 25 | 22 | 22 | 10 | 1.99e-10 |
| Study 2 Chow FF3: Global financial crisis | 25 | 19 | 19 | 17 | 2.30e-10 |
| Study 2 Chow FF3: COVID-19 shock | 25 | 21 | 21 | 16 | 7.67e-10 |
| Study 2 Chow FF5: Post-1973 oil shock | 25 | 14 | 9 | 6 | 3.06e-05 |
| Study 2 Chow FF5: Start of 1990s | 25 | 22 | 22 | 11 | 9.18e-11 |
| Study 2 Chow FF5: Global financial crisis | 25 | 20 | 20 | 18 | 1.36e-18 |
| Study 2 Chow FF5: COVID-19 shock | 25 | 22 | 22 | 18 | 7.32e-14 |
| Study 2 sup-F FF5 | 25 | 20 | 20 | 15 | 0.001 |
| Study 2 regime interaction trailing_realized_vol: const | 25 | 1 | 0 | 0 | 0.026 |
| Study 2 regime interaction trailing_realized_vol: MktRF | 25 | 1 | 0 | 0 | 0.010 |
| Study 2 regime interaction trailing_realized_vol: SMB | 25 | 11 | 8 | 4 | 0.001 |
| Study 2 regime interaction trailing_realized_vol: HML | 25 | 4 | 0 | 0 | 0.006 |
| Study 2 regime interaction trailing_realized_vol: RMW | 25 | 4 | 0 | 0 | 0.003 |
| Study 2 regime interaction trailing_realized_vol: CMA | 25 | 3 | 0 | 0 | 0.016 |
| Study 2 regime interaction lagged_vix_last: const | 25 | 1 | 0 | 0 | 0.040 |
| Study 2 regime interaction lagged_vix_last: MktRF | 25 | 0 | 0 | 0 | 0.122 |
| Study 2 regime interaction lagged_vix_last: SMB | 25 | 2 | 0 | 0 | 0.029 |
| Study 2 regime interaction lagged_vix_last: HML | 25 | 3 | 2 | 0 | 0.003 |
| Study 2 regime interaction lagged_vix_last: RMW | 25 | 5 | 1 | 1 | 4.22e-04 |
| Study 2 regime interaction lagged_vix_last: CMA | 25 | 3 | 1 | 1 | 8.69e-04 |
| Study 2 regime interactions RV: all 150 tests | 150 | 24 | 0 | 0 | 0.001 |

The inventory lists 25 pre-declared families and makes the multiple-testing structure of the project explicit. In 10 families no hypothesis survives BH correction at 5%. This does not mean the raw p-values are uninformative; it means that once the number of portfolios and terms under examination is taken into account, the evidence is weaker than a list of raw p-values would suggest. Readers who prefer a stricter family-wise error guarantee can use the Bonferroni column; the difference between the two columns shows the power cost of that choice.

## 8.3 Forecast specification sensitivity

**Table 21.** Ridge penalty sensitivity for the primary feature set. Alpha = 0 is the OLS model; larger alpha shrinks coefficients toward zero after training-window standardisation. Five of the eight grid values are shown; the full grid is in results/tables/study04_ridge_alpha_sensitivity.csv.

| Scheme | Ridge alpha | OOS R² | DM stat | DM p |
| --- | --- | --- | --- | --- |
| Expanding | 0 | -1.72% | 1.18 | 0.239 |
| Expanding | 1 | -1.69% | 1.17 | 0.244 |
| Expanding | 10 | -1.46% | 1.07 | 0.284 |
| Expanding | 100 | -0.48% | 0.49 | 0.624 |
| Expanding | 1000 | 0.33% | -0.85 | 0.394 |
| Rolling 120m | 0 | -9.46% | 3.32 | 8.88e-04 |
| Rolling 120m | 1 | -9.13% | 3.28 | 0.001 |
| Rolling 120m | 10 | -7.05% | 2.97 | 0.003 |
| Rolling 120m | 100 | -2.06% | 1.78 | 0.075 |
| Rolling 120m | 1000 | -0.05% | 0.19 | 0.849 |

Shrinkage helps, but not enough to create statistically credible predictability. In the expanding scheme OOS R² rises monotonically from -1.72% at alpha = 0 to 0.33% at alpha = 1000, but the Diebold-Mariano p-value at the best point is 0.394. In the rolling scheme the best grid point is alpha = 1000 with OOS R² -0.05% (DM p = 0.849). The pattern is that of a weak signal being progressively shrunk toward the historical mean: as alpha grows, the forecast approaches the benchmark and OOS R² approaches zero from below. At no penalty does a model achieve a positive OOS R² with a DM p-value below 5%. The pre-specified alpha = 10 used in Study 3 was not chosen to optimise this table, and choosing the best-performing alpha after seeing the evaluation sample would itself be a form of look-ahead bias.

![Figure 13. Out-of-sample R² against the ridge penalty (log scale) for expanding and rolling windows. Performance improves monotonically as coefficients are shrunk toward zero, approaching the historical-mean benchmark from below without crossing it with statistical significance.](../figures/study04_ridge_sensitivity.png)

**Figure 13.** Out-of-sample R² against the ridge penalty (log scale) for expanding and rolling windows. Performance improves monotonically as coefficients are shrunk toward zero, approaching the historical-mean benchmark from below without crossing it with statistical significance.

**Table 22.** Feature-set sensitivity: 24 combinations of six predictor sets, two training schemes and OLS or ridge (alpha = 10). OOS R² is relative to the respective historical-mean benchmark. RV12 alone achieves the best OOS R² but with a DM p-value far from significance.

| Feature set | Scheme | Model | OOS R² | DM p |
| --- | --- | --- | --- | --- |
| All seven (factors + RV12) | Expanding | OLS | -1.72% | 0.239 |
| All seven (factors + RV12) | Expanding | Ridge | -1.46% | 0.284 |
| All seven (factors + RV12) | Rolling 120m | OLS | -9.46% | 8.88e-04 |
| All seven (factors + RV12) | Rolling 120m | Ridge | -7.05% | 0.003 |
| Six factors only | Expanding | OLS | -2.27% | 0.077 |
| Six factors only | Expanding | Ridge | -2.02% | 0.088 |
| Six factors only | Rolling 120m | OLS | -8.69% | 8.76e-04 |
| Six factors only | Rolling 120m | Ridge | -6.54% | 0.002 |
| Traditional three factors | Expanding | OLS | -0.92% | 0.280 |
| Traditional three factors | Expanding | Ridge | -0.82% | 0.298 |
| Traditional three factors | Rolling 120m | OLS | -3.12% | 0.020 |
| Traditional three factors | Rolling 120m | Ridge | -2.50% | 0.037 |
| RV12 only | Expanding | OLS | 0.53% | 0.470 |
| RV12 only | Expanding | Ridge | 0.55% | 0.438 |
| RV12 only | Rolling 120m | OLS | -0.68% | 0.471 |
| RV12 only | Rolling 120m | Ridge | -0.49% | 0.573 |
| MktRF only | Expanding | OLS | -0.62% | 0.391 |
| MktRF only | Expanding | Ridge | -0.57% | 0.405 |
| MktRF only | Rolling 120m | OLS | -1.29% | 0.190 |
| MktRF only | Rolling 120m | Ridge | -1.10% | 0.223 |
| Momentum only | Expanding | OLS | -0.44% | 0.009 |
| Momentum only | Expanding | Ridge | -0.42% | 0.010 |
| Momentum only | Rolling 120m | OLS | -1.93% | 0.011 |
| Momentum only | Rolling 120m | Ridge | -1.73% | 0.013 |

The feature-set grid delivers a more nuanced but still negative result. Only 2 of the 24 combinations produce a positive OOS R², and 0 of those is significant at 5% by the Diebold-Mariano test. The best combination is rv12 only with expanding windows and ridge at 0.55% (DM p = 0.438). Trailing volatility is the only single predictor with even a hint of signal, which is consistent with the descriptive correlations. It would be a mistake to promote that specification after observing the evaluation results: it is one cell in a 24-cell grid, its p-value is far above conventional thresholds, and its rolling-window counterpart has a negative OOS R². The momentum-only model is significantly worse than the mean, as the negative autocorrelation of momentum at short horizons would suggest.

![Figure 14. Feature-set sensitivity of out-of-sample OLS forecasts. Each point is the OOS R² of one predictor set under expanding and rolling schemes. Most combinations lie below zero; the RV12-only specification is the sole consistent exception, but it is statistically indistinct from the historical mean.](../figures/study04_feature_set_sensitivity.png)

**Figure 14.** Feature-set sensitivity of out-of-sample OLS forecasts. Each point is the OOS R² of one predictor set under expanding and rolling schemes. Most combinations lie below zero; the RV12-only specification is the sole consistent exception, but it is statistically indistinct from the historical mean.

**Table 23.** Training-window sensitivity: expanding windows with minimum 60, 120 or 240 months, and rolling windows of 60, 120 or 240 months, for OLS and ridge (alpha = 10). All 12 configurations have negative out-of-sample R².

| Training window | Model | n | OOS R² | DM stat | DM p |
| --- | --- | --- | --- | --- | --- |
| Expanding, min 60m | OLS | 688 | -2.75% | 1.86 | 0.063 |
| Expanding, min 60m | Ridge | 688 | -2.19% | 1.65 | 0.098 |
| Expanding, min 120m | OLS | 628 | -1.72% | 1.18 | 0.239 |
| Expanding, min 120m | Ridge | 628 | -1.46% | 1.07 | 0.284 |
| Expanding, min 240m | OLS | 508 | -1.51% | 1.06 | 0.290 |
| Expanding, min 240m | Ridge | 508 | -1.36% | 1.00 | 0.320 |
| Rolling 60m | OLS | 688 | -22.42% | 4.93 | 8.15e-07 |
| Rolling 60m | Ridge | 688 | -12.62% | 4.01 | 6.12e-05 |
| Rolling 120m | OLS | 628 | -9.46% | 3.32 | 8.88e-04 |
| Rolling 120m | Ridge | 628 | -7.05% | 2.97 | 0.003 |
| Rolling 240m | OLS | 508 | -5.98% | 2.98 | 0.003 |
| Rolling 240m | Ridge | 508 | -5.12% | 2.83 | 0.005 |

Training-window sensitivity is unambiguous: all 12 configurations have negative OOS R². The least negative is expanding, min 240m with ridge at -1.36%; the most negative is rolling 60-month OLS at -22.42%. Longer rolling windows perform better than short ones because they reduce estimation variance, but even a 240-month window does not recover positive performance. The primary expanding-window choice is therefore not selected to make forecasting look good; if anything, expanding windows with long histories are the most favourable of the schemes examined.

## 8.4 Permutation placebo test and verdict summary

**Table 24.** Permutation placebo test for the four primary forecast specifications. For each specification the target series is permuted 199 times (seed 20260501) and the full walk-forward pipeline is rerun. Skill p is the one-sided share of placebo OOS R² values at least as large as the actual value, with add-one correction.

| Scheme | Model | Actual OOS R² | Placebo mean | Placebo 5% | Placebo 95% | Placebo max | Skill p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Expanding | ols | -1.72% | -2.81% | -4.64% | -1.34% | 0.00% | 0.150 |
| Expanding | ridge | -1.46% | -2.45% | -4.07% | -1.04% | 0.22% | 0.140 |
| Rolling 120m | ols | -9.46% | -8.16% | -10.71% | -5.50% | -4.24% | 0.755 |
| Rolling 120m | ridge | -7.05% | -6.15% | -8.32% | -3.97% | -2.66% | 0.710 |

The placebo test compares each model's actual OOS R² with the distribution generated by breaking the link between features and next-month returns through random permutation of the target values (which preserves the marginal distribution of returns but not their temporal dependence). A skilful model should lie far in the right tail. Instead, the expanding models sit near or slightly above the placebo median, and the rolling models lie below most placebo draws. The smallest one-sided skill p-value is 0.140 for expanding ridge, nowhere near 5%. The placebo distributions also show how much variation in OOS R² arises purely from noise: even with no genuine relationship, OOS R² values range over several percentage points across permutations. That sampling variability is a useful benchmark against which to judge the small negative R² values of the primary models.

![Figure 15. Permutation placebo distributions of OOS R² for the four primary forecast specifications (199 target permutations, seed 20260501). The vertical markers show the actual OOS R². None of the actual forecasts lies in the right tail of its placebo distribution.](../figures/study04_placebo_distribution.png)

**Figure 15.** Permutation placebo distributions of OOS R² for the four primary forecast specifications (199 target permutations, seed 20260501). The vertical markers show the actual OOS R². None of the actual forecasts lies in the right tail of its placebo distribution.

**Table 25.** Pre-stated robustness verdicts. Each check has a written criterion fixed before the robustness results were examined, the observed evidence and one of three labels: supported, fragile or not supported. Failed checks are retained and discussed rather than omitted.

| Check | Verdict | Evidence | Criterion |
| --- | --- | --- | --- |
| S1 explanatory power | supported | Mean adjusted R2: CAPM 0.732, FF3 0.910, FF5 0.915. | Monotone increase from CAPM to FF5. |
| S1 pricing-error reduction FF5 vs FF3 | not supported | Mean \|alpha\|: FF3 1.072pp vs FF5 1.087pp; median \|alpha\| 0.731pp vs 0.823pp. | FF5 mean and median \|alpha\| lower than FF3. |
| S1 residual pricing errors | supported | FF5 GRS F=3.31, p=1.29e-07; BH-significant individual alphas 5/25. | GRS rejects zero alphas jointly at 5%. |
| S1 HAC lag sensitivity (FF5) | supported | FF5 raw-significant alpha counts over lags {0,3,6,12}: 0:8, 3:8, 6:7, 12:7; BH counts: 0:5, 3:5, 6:5, 12:5. | Raw and BH-significant counts each vary by at most 2 alphas across lags. |
| S1 HAC lag sensitivity (CAPM) | fragile | CAPM raw-significant alpha counts over lags {0,3,6,12}: 0:11, 3:10, 6:9, 12:8; BH counts: 0:7, 3:0, 6:0, 12:0. | Raw and BH-significant counts each vary by at most 2 alphas across lags. |
| S4 bootstrap vs HAC alphas | supported | Block-12 moving-block 95% CI excludes zero for 6/25 FF5 alphas; bootstrap raw p<0.05 for 6/25, BH for 5/25; HAC raw significant 7/25. | Bootstrap and HAC agree within +/-3 significant alphas. |
| S2 coefficient stability | not supported | Share of rolling windows whose 95% CI covers full-sample coefficient: const 0.93, MktRF 0.86, SMB 0.79, HML 0.77, RMW 0.80, CMA 0.86. | All terms have coverage >= 0.90. |
| S2 structural breaks at crises | supported | FF5 Chow BH rejections: GFC 20/25, COVID 22/25; sup-F BH rejects 20/25. | At least half of portfolios reject stability at both GFC and COVID after BH. |
| S2 volatility-regime exposures | not supported | Trailing-vol regime: all-term BH rejections 0/150; within-term BH rejections biggest for SMB 8/25. | At least 10% of regime interactions survive all-term BH correction. |
| S3 OOS predictability vs historical mean | not supported | Best non-benchmark OOS R2 across primary specifications: -1.46% (all OLS/ridge models/schemes); expanding OLS OOS R2=-1.72%. | At least one primary specification has OOS R2 > 0 and DM p<0.05. |
| S3 ridge vs OLS predictability | not supported | Ridge alpha=10 OOS R2: expanding -1.46%, rolling -7.05%; best ridge alpha=1000 (expanding) OOS R2=0.33%, DM p=0.394. | At least one ridge alpha has OOS R2 > 0 with DM p<0.05. |
| S3 feature-set sensitivity | not supported | Best OOS R2 across 6 feature sets, 2 schemes, OLS/ridge: 0.55% (rv12_only, expanding, ridge), DM p=0.438. | At least one feature set has OOS R2 > 0 with DM p<0.05. |
| S3 placebo/permutation test | not supported | Smallest one-sided placebo p-value across 4 primary specifications: 0.140 (actual OOS R2 negative / below placebo median). | At least one specification beats 95% of placebo OOS R2 values (p<0.05). |

Overall, 5 of the 13 pre-stated checks are supported, 7 are not supported and 1 are fragile. The supported checks cover explanatory power, the joint and individual rejection of zero alphas, the stability of FF5 HAC inference across bandwidths, the agreement between bootstrap and HAC inference, and the presence of structural breaks around major crises. The failed checks are informative rather than embarrassing: FF5 does not improve mean or median absolute alpha over FF3; coefficient paths are too unstable for full-sample coverage to reach 90%; volatility-regime exposure differences do not survive all-family multiple-testing control; and the forecasting models fail to beat the historical mean under every sensitivity examined. The fragility of the CAPM HAC results is flagged explicitly. These labels should be carried into any summary of the project: the evidence is strong for time variation in factor exposures and for the limits of simple monthly return forecasting, and weak for regime-specific exposure shifts or incremental FF5 pricing gains.

# 9. Limitations

The design is deliberately narrow, and several limitations follow directly from its scope. They are grouped here by theme so that readers can judge which conclusions are likely to be robust to extensions and which are specific to the choices made.

## 9.1 Data and measurement limitations

- **Academic test assets.** The 25 value-weighted size and book-to-market portfolios are academic constructions from the French Data Library. They are not directly tradable, and value weighting understates small illiquid stocks. Conclusions about alphas do not translate into after-cost investment performance, and no transaction costs, taxes, borrowing constraints or capacity limits are modelled.
- **Sample and vintage.** The data snapshot is dated 2026 and ends in October 2026. French data are revised occasionally; preserving the raw downloads and checksums makes this run reproducible, but results may differ on a later vintage. The sample begins in July 1963 because the profitability and investment factors from the five-factor file start then; this excludes the earlier CAPM/French period and may affect subperiod comparisons.
- **Factor definitions.** SMB, HML, RMW and CMA are 2x3 sort constructions and momentum is the standard Carhart factor. Alternative factor definitions (for example q-factors or industry-based factors) could produce different loadings and alphas. The report does not claim to identify the true factor structure.
- **VIX availability.** The daily VIX series begins in 1990, so the VIX-based regime cannot classify most of the first three decades and the lagged-VIX tests rest on roughly 430 months. The trailing-return volatility regime covers almost the full sample but is mechanically smoothed over 12 months and is a statistical state rather than an economic regime.

## 9.2 Econometric limitations

- **GRS assumptions.** The GRS test assumes joint normal, homoskedastic and serially uncorrelated residuals. Residual diagnostics overwhelmingly reject these assumptions, so the GRS p-values are indicative rather than exact. The HAC alpha tests and the moving-block bootstrap provide robustness, but neither is a panacea: HAC standard errors can be downward-biased in small samples, and the bootstrap p-values are discrete at 499 replications.
- **Chow and sup-F tests.** The Chow test treats the break date as known and tests stability of all coefficients jointly, including the intercept; it does not identify which parameter changed. The sup-F wild bootstrap uses the pooled residuals under the null, which may be misleading if the errors are strongly heteroskedastic across the break. Break dates at major crises are consistent with parameter changes, but they may also reflect changes in factor variances and covariances or in the composition of the portfolios themselves.
- **Regime definitions and interpretation.** The high/low volatility states are defined by trailing information relative to an expanding median. They are predictive in the sense of being measurable before the month begins, but they are statistical constructs, not structural economic regimes. The NBER recession dummy is used only descriptively because it is published with a lag. The two volatility proxies disagree on many months, and the interaction tests have limited power because high- and low-volatility months alternate and factor returns are noisy.
- **Multiple testing across the whole project.** Corrections are applied within pre-declared families, not across every test in the report. This is standard practice but means that a few results significant at 5% within one family would not survive a correction across all families. The Study 4 inventory reports the full set of families so readers can apply their own threshold if desired.

## 9.3 Forecasting limitations

- **Narrow predictor set.** The models use six factor returns and trailing realised volatility. Macroeconomic predictors such as valuation ratios, term spreads, credit spreads or inflation, which have been studied extensively in the equity premium prediction literature, are absent. The negative result is about this predictor set, not about all possible predictors.
- **Linear and ridge specifications.** Nonlinearities, regime-switching models, interactions and time-varying parameter models are not considered. The design favours transparency and leakage-free validation over flexibility. The historical-mean benchmark is simple and hard to beat monthly; the weak signal in factor returns may be more useful in portfolio contexts or at other horizons.
- **No trading interpretation.** Forecast accuracy is evaluated statistically. No position sizing, turnover, transaction costs, risk controls or performance attribution are modelled, and negative OOS R² does not by itself imply that a trading rule loses money. The report makes no profitability claim in either direction.
- **Placebo test power.** The permutation placebo holds the feature matrix fixed and reassigns targets. It is a clean test of the null of no relationship, but with 199 permutations the smallest attainable one-sided p-value is 1/200 = 0.005. The test is adequate for the observed results, which are far from significance, but would have limited resolution for a borderline model.

## 9.4 Scope and reproducibility limitations

The project is self-contained: it does not test international markets, corporate bonds, derivatives or alternative asset classes, and it does not condition factor models on firm-level characteristics. Replication requires access to the same French and FRED files or the provided user-data fallback; the reproducible path uses the preserved raw files and fixed seeds. Software versions matter at the margins, and the exact numerical results depend on the library versions listed in the repository's dependency files. None of these limitations undermines the main qualitative conclusions, but each bounds the generality of the specific numbers reported.

# 10. Conclusions

This report has examined factor models, parameter stability and out-of-sample return predictability using 760 monthly observations on 25 U.S. equity portfolios and a transparent set of independently implemented econometric tools. The answers to the four research questions can be summarised as follows.

- **Factor models (RQ1).** Multi-factor models explain a large share of monthly portfolio variation: mean adjusted R² rises from 0.732 for the CAPM to 0.910 for FF3 and 0.915 for FF5. The GRS test rejects zero alphas for all three models, and a handful of individual alphas survive false-discovery-rate control. FF5 does not, however, reduce mean or median absolute alpha relative to FF3 in this sample, so the additional profitability and investment factors improve explanatory power rather than uniformly shrinking pricing errors.
- **Stability (RQ2).** Factor exposures are not stable. Sixty-month rolling coefficients show substantial drift, frequent sign flips in RMW and CMA loadings, and full-sample coefficients often fall outside rolling 95% confidence intervals. Known-date Chow tests reject stability for most portfolios around 1990, 2007 and 2020 after BH correction, and a wild-bootstrap sup-F test rejects stability for 20 of 25 FF5 portfolios. Subsample estimates differ materially. Causally defined high-volatility months show only weak and specification-dependent exposure differences; none survives correction across all 150 portfolio-term tests, and the volatility proxies agree only partially. Volatility states should not be equated with structural economic regimes.
- **Out-of-sample predictability (RQ3).** Next-month market excess returns are not predictable out of sample with the pre-specified factor and realized-volatility features. Every primary OLS and ridge specification has negative OOS R², ranging from -1.72% to -9.46%. Diebold-Mariano tests reject the rolling models in favour of the historical mean and do not reject for the expanding models. The result is consistent across subperiods and survives every specification check in Study 4.
- **Robustness (RQ4).** Of the 13 pre-stated checks, 5 are supported, 1 is fragile and 7 are not supported. Inference for FF5 alphas is robust to Newey-West bandwidth and agrees with moving-block bootstrap intervals; CAPM alpha significance is fragile. Ridge shrinkage, alternative feature sets and alternative training windows all fail to produce statistically credible forecasting skill, and permutation placebo tests confirm the absence of skill.

Taken together, the results paint a coherent picture. The standard factor models remain powerful descriptive tools for the cross-section, but their parameters evolve with the economic and market environment, and that evolution helps explain why simple time-series forecasts from factor returns fail. The lesson for empirical practice is not that factor models are useless or that markets are efficient in some absolute sense; it is that full-sample estimates should be accompanied by explicit stability diagnostics, joint and multiple-testing control, and leakage-free out-of-sample evaluation before either pricing conclusions or predictive claims are taken seriously.

Several natural extensions follow without changing the project's focused character: extending the predictor set with valuation and macro variables; allowing for time-varying parameters or regime-switching in the factor regressions; testing the stability conclusions on alternative factor definitions and international portfolios; and examining whether instability in factor loadings itself forecasts changes in expected returns. Each would require the same discipline of pre-specified tests, honest reporting of failures and strict separation between statistical evidence and economic interpretation.

# References

- Ang, A., and Bekaert, G. (2002). Regime switches in interest rates. *Journal of Business & Economic Statistics*, 20(2), 163-182.
- Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289-300.
- Bonferroni, C. E. (1936). Teoria statistica delle classi e calcolo delle probabilita. *Pubblicazioni del R Istituto Superiore di Scienze Economiche e Commerciali di Firenze*, 8, 3-62.
- Breusch, T. S. (1978). Testing for autocorrelation in dynamic linear models. *Australian Economic Papers*, 17(31), 334-355.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*, 52(1), 57-82.
- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica*, 28(3), 591-605.
- Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987-1007.
- Fama, E. F., and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3-56.
- Fama, E. F., and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1-22.
- Gibbons, M. R., Ross, S. A., and Shanken, J. (1989). A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121-1152.
- Godfrey, L. G. (1978). Testing against general autoregressive and moving average error models when the regressors include lagged dependent variables. *Econometrica*, 46(6), 1293-1301.
- Goyal, A., and Welch, I. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455-1508.
- Jarque, C. M., and Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255-259.
- Kothari, S. P., Shanken, J., and Sloan, R. G. (1995). Another look at the cross-section of expected stock returns. *Journal of Finance*, 50(1), 185-224.
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.
- Rademacher, H. (1922). Einige Satze uber Reihen von allgemeinen Orthogonalfunktionen. *Mathematische Annalen*, 87, 112-138.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267-288.
- Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55-67.
- Welch, I., and Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455-1508.
- Kenneth R. French Data Library. Dartmouth College. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html (accessed 2026).
- Federal Reserve Bank of St. Louis, FRED. CBOE Volatility Index: VIX (VIXCLS) and NBER-Based Recession Indicators for the United States (USREC). https://fred.stlouisfed.org (accessed 2026).
- Newey, W. K., and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4), 631-653.

# Appendix A. Reproducibility and output inventory

All results in this report are generated from the four study scripts in `experiments/`. The workflow is deterministic given the preserved raw files: the pipeline never downloads automatically during an experiment run if raw files already exist, all resampling and permutation procedures use explicit seeds, and every figure and table is regenerated from the processed panels. The command sequence is:

- Create a Python 3.11+ environment and install the package with its dependencies (`pip install -e .`).
- Run `python -m factor_stability.data` to verify raw downloads, write processed Parquet panels and the provenance manifest, and confirm checksums.
- Run `python experiments/run_all.py` to execute Study 1, Study 2, Study 3 and Study 4 in order and then rebuild this report and the Markdown mirror.
- Run `pytest -q` to execute the synthetic-data verification suite, which checks independent estimator implementations against reference libraries and tests anti-leakage and missing-data behaviour.
- Inspect the dashboard with `streamlit run app/dashboard.py`, which reads the stored result tables and figures without recomputing any estimate.

The report builder itself is deterministic apart from the generation date on the cover. It reads the result tables from `results/tables`, formats the numbers, embeds the figures from `results/figures`, and writes `results/reports/technical_report.pdf` together with a Markdown mirror. No numerical result is typed into the report prose by hand; every figure cited in the text is pulled from a table, and a missing table or figure raises an error rather than producing placeholder content.

**Table 26.** Inventory of the stored outputs used by this report and the dashboard. All tables are CSV files in results/tables and all figures are PNG files in results/figures.

| Study | Focus | Stored outputs | Script | Main contents |
| --- | --- | --- | --- | --- |
| Study 1 | Factor models | 8 tables, 3 figures | study_01_factor_models.py | coefficients, alphas, GRS, diagnostics, loadings, descriptives |
| Study 2 | Stability | 15 tables, 4 figures | study_02_factor_stability.py | coefficient paths, stability metrics, Chow and sup-F tests, subperiods, regimes |
| Study 3 | Predictability | 7 tables, 3 figures | study_03_predictability.py | forecasts, evaluation, DM tests, subperiod metrics, rolling OOS R2 |
| Study 4 | Robustness | 10 tables, 5 figures | study_04_robustness.py | HAC lags, bootstrap, multiple testing, ridge, features, windows, placebo, verdicts |

**Table 27.** Preserved raw source files with truncated SHA-256 checksums and sources. Full checksums, download years and URLs are recorded in data/processed/manifest.json and docs/data_sources.md.

| Raw file | SHA-256 (first 16) | Bytes | Source |
| --- | --- | --- | --- |
| F-F_Research_Data_5_Factors_2x3_CSV.zip | d261c5ca313a9538 | 11,961 | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip |
| F-F_Research_Data_Factors_CSV.zip | f1a8f8fbe751f733 | 13,094 | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip |
| F-F_Momentum_Factor_CSV.zip | ea83a1f0152077a6 | 5,612 | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip |
| 25_Portfolios_5x5_CSV.zip | 2620276e6c6bc05e | 549,792 | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip |
| factors_source |  | 0 |  |
| portfolios_source |  | 0 |  |
| VIXCLS.csv | 2742f1e6a9ea586c | 162,326 | https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS |
| USREC.csv | 30b9e2eab8edc85b | 26,855 | https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC |

The synthetic-data test suite is kept separate from the empirical results. It verifies that the independent OLS and HAC estimators recover known coefficients and match statsmodels reference covariance matrices; that rolling and expanding windows align correctly; that causal regime labels never use future observations; that moving-block bootstrap draws are reproducible from seeds; that Bonferroni and Benjamini-Hochberg adjustments match direct calculations; that Diebold-Mariano statistics match a reference variance computation; and that modifying future targets or features leaves earlier walk-forward forecasts unchanged. Empirical findings in Sections 5 to 8 come only from the real-data scripts, not from the synthetic test fixtures.

---

*Generated programmatically in 2026 from the result tables and figures in `results/tables` and `results/figures`. Companion documentation: `docs/methodology.md`, `docs/data_sources.md`, `docs/limitations.md`.*
