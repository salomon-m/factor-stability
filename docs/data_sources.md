# Data Sources, Sample Construction and Provenance

This document records where every observation comes from, how the raw files are preserved and checked, and how the analysis panels are constructed. All empirical results in the project use genuinely historical data. No observation is simulated, imputed, back-filled or fabricated. Synthetic data exist only inside the offline test suite (`src/factor_stability/validation.py`) and are never used by any study script.

## 1. At a glance

| Item | Value |
| --- | --- |
| Primary equity data | Kenneth R. French Data Library, Dartmouth College |
| Macro / regime data | FRED (Federal Reserve Bank of St. Louis): `VIXCLS`, `USREC` |
| Download year | 2026 (recorded in `data/processed/manifest.json`) |
| Processed sample | July 1963 to October 2026, 760 complete monthly observations |
| Frequency | Monthly; each return refers to the named calendar month |
| Units | Decimal monthly returns (provider percent values divided by 100) |
| Test assets | 25 value-weighted portfolios formed on size and book-to-market (5 × 5) |
| Factors | `MktRF`, `SMB`, `HML`, `RMW`, `CMA`, `Mom`, `RF` |
| Missing data on the sample | None for factors and portfolios; VIX is missing for 318 months before 1990 |
| Rows dropped | 0 |

## 2. Raw downloads

Every raw download is stored unchanged under `data/raw/`. The checksum, byte count and download year are computed from the stored file and written to the `sources` block of `data/processed/manifest.json`. The table below reproduces the manifest values at the time of the study run.

| Raw file | Provider | URL | Downloaded (year) | Bytes | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `F-F_Research_Data_5_Factors_2x3_CSV.zip` | Kenneth R. French Data Library | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip` | 2026 | 11,961 | `d261c5ca313a95388bd06ccbd619ab2ea89e903460542ae7b3afe1ee8e4a9422` |
| `F-F_Research_Data_Factors_CSV.zip` | Kenneth R. French Data Library | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip` | 2026 | 13,094 | `f1a8f8fbe751f733e5d4382744cbf0732160a288f10af8aba400867d8fa029ba` |
| `F-F_Momentum_Factor_CSV.zip` | Kenneth R. French Data Library | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip` | 2026 | 5,612 | `ea83a1f0152077a624330ebe273e38b7e2c817c51950acf5365fd299b25ac60b` |
| `25_Portfolios_5x5_CSV.zip` | Kenneth R. French Data Library | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip` | 2026 | 549,792 | `2620276e6c6bc05e53ced0e329e4285ade808c5f27e195e4bf4615a87e1b1e81` |
| `VIXCLS.csv` | FRED | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS` | 2026 | 162,326 | `2742f1e6a9ea586c4068d2fa423137bbf6141f1a8a27cc50b2e774d60df2d960` |
| `USREC.csv` | FRED | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC` | 2026 | 26,855 | `30b9e2eab8edc85be57f44080107f65f21b48efc05cb74a81066f4efa8bf0b2c` |

### What each source contributes

- **`F-F_Research_Data_5_Factors_2x3_CSV.zip`** — the Fama–French five factors (`Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`) plus the one-month Treasury bill rate (`RF`). The monthly block is parsed; the annual block below it is ignored.
- **`F-F_Research_Data_Factors_CSV.zip`** — the three-factor file (`Mkt-RF`, `SMB`, `HML`, `RF`). It is preserved for provenance and cross-checking; the processed factor panel uses the five-factor file, whose `Mkt-RF` and `SMB` columns are the same series, and the FF3 regressions use the `MktRF`, `SMB` and `HML` columns of the processed panel.
- **`F-F_Momentum_Factor_CSV.zip`** — the momentum factor (`Mom`), used as a forecasting feature and in the feature-set robustness checks.
- **`25_Portfolios_5x5_CSV.zip`** — the section headed `Average Value Weighted Returns -- Monthly` is parsed to obtain the 25 value-weighted portfolio returns on size and book-to-market sorts. Equal-weighted and annual sections are not used.
- **`VIXCLS.csv`** — daily closing VIX values from 2 January 1990 through 2026 (9,640 rows). Aggregated to monthly mean (`VIX_mean`) and last available daily close (`VIX_last`). Only the last close is used by the regime classifier, and it is lagged one month.
- **`USREC.csv`** — monthly NBER recession indicator (0/1). Used **descriptively only**: to compare the coverage of the causal volatility states with NBER recessions. It never defines a regime, filters the sample or enters a regression.

### Vintage and coverage notes

- The French downloads are live files without explicit vintage identifiers; the SHA-256 checksums above pin the exact vintage used. Re-downloading at a later date can extend the sample and will change the checksums. The processed sample ends in October 2026 because that is the last complete month common to the factor, momentum and portfolio files at download time.
- The raw VIX file extends beyond the end of the equity sample in 2026. The processed macro panel is aligned to the common factor/portfolio calendar, so the last processed month is 2026-10-31 and no future VIX values enter any analysis.
- No vintage or release-date information is available for the NBER indicator beyond the downloaded series itself; it is used descriptively.
- These are US equity return series in nominal terms. No inflation adjustment or detrending is applied. No seasonal adjustment is applied.

## 3. Processed panels

`python -m factor_stability.data` (or `prepare_data()` in `src/factor_stability/data.py`) reads the raw files, applies the transformations below and writes three Parquet panels plus the JSON manifest to `data/processed/`:

| File | Rows | Columns | Contents |
| --- | ---: | --- | --- |
| `factors.parquet` | 760 | 7 | `MktRF`, `SMB`, `HML`, `RMW`, `CMA`, `Mom`, `RF` in decimal monthly units |
| `portfolios.parquet` | 760 | 25 | Value-weighted size/BM portfolio **excess** returns (portfolio return minus `RF`) |
| `macro.parquet` | 760 | 3 | `VIX_mean`, `VIX_last`, `Recession`, aligned to the factor calendar |
| `manifest.json` | — | — | Sources, SHA-256 checksums, sample description, frame descriptions, transformations, missingness |

Column names of the 25 portfolios follow the French file: `SMALL LoBM`, `ME1 BM2` … `ME1 BM4`, `SMALL HiBM` (size quintile 1); `ME2 BM1` … `ME2 BM5` (quintile 2) up to `BIG LoBM`, `ME5 BM2` … `ME5 BM4`, `BIG HiBM` (size quintile 5). `ME1`/`SMALL` is the smallest size quintile and `BM1`/`LoBM` the lowest book-to-market quintile.

### Transformations (exact)

1. **Date parsing.** French monthly tables have a six-digit `YYYYMM` key. Dates are mapped to month-end calendar dates (`Period(...).to_timestamp(how="end").normalize()`). FRED dates are parsed as calendar dates; `USREC` is mapped to month-end.
2. **French percent to decimal.** All French monthly returns (factors and portfolios) are divided by 100.
3. **Excess returns.** Portfolio excess returns are the value-weighted portfolio return minus the one-month T-bill `RF` from the five-factor file for the same month. `MktRF` is already an excess return in the source file.
4. **Momentum join.** `Mom` is joined by month-end date to the five-factor panel with an inner join.
5. **VIX aggregation.** Daily VIX closes are grouped by calendar month. `VIX_mean` is the mean of non-missing daily closes and `VIX_last` is the last non-missing close in the month. Missing holiday quotes, if present, are ignored by the group operations. The parser converts blank and `.` tokens to missing (`NaN`) rather than zero.
6. **Recession indicator.** `USREC` is reindexed to month-end dates and aligned to the sample calendar.
7. **Common calendar and completeness.** The factor and portfolio panels are aligned on the intersection of their monthly indices. Missingness is counted on that common calendar before any row selection. Rows with any missing factor or portfolio value are dropped after recording the counts. In the current data **no rows are dropped** and there are **no missing factor or portfolio values**.
8. **No further adjustments.** There is no detrending, winsorisation, imputation, interpolation, seasonal adjustment or outlier removal.

### Missingness in the current vintage

| Block | Missing count | Detail |
| --- | ---: | --- |
| Factors on the common calendar | 0 | All seven columns complete over 760 months |
| Portfolios on the common calendar | 0 | All 25 columns complete over 760 months |
| `VIX_mean` / `VIX_last` on the sample | 318 months | VIX starts in January 1990; available for 442 of 760 sample months |
| `Recession` on the sample | 0 | Complete over 760 months |
| Rows dropped for incomplete overlap | 0 | — |

Missing VIX months are left missing. Regime labels that require VIX are `NaN` before 1991 (one lag plus a 12-month minimum history) and those months are excluded only from the VIX-specific regime regressions, never from the equity analyses.

## 4. Sample used by each study

| Study | Sample | Notes |
| --- | --- | --- |
| Study 1 — factor models | 1963-07-31 to 2026-10-31, 760 months | Full-sample HAC regressions for 25 portfolios |
| Study 2 — stability | 1963-07-31 to 2026-10-31, 760 months | Rolling-60 and expanding (60-observation minimum) paths each have 701 windows, 1968-06-30 to 2026-10-31; subsamples: 1963-07 to 1992-12 (354), 1993-01 to 2009-12 (204), 2010-01 to 2026-10 (202) |
| Study 2 — regimes | RV12 regime: 725 classified months (1966-06-30 to 2026-10-31); VIX regime: 430 classified months (1991-01-31 to 2026-10-31) | RV12 state needs a 12-month volatility window plus a 24-month median history; VIX state needs 12 lagged monthly observations of the expanding median |
| Study 3 — forecasting | Forecast panel 748 rows, origins 1964-06-30 to 2026-09-30, targets 1964-07-31 to 2026-10-31 | Initial training window 120 months; 628 evaluation months, targets 1974-07-31 to 2026-10-31 |
| Study 4 — robustness | Same samples as Studies 1 and 3 | Bootstrap uses the 760-month FF5 regression sample; placebo uses the 628 evaluation months |

## 5. User-provided data (offline fallback)

No network connection is required if raw files already exist in `data/raw/`, or if the user supplies their own wide-format CSV or Parquet files. The fallback is implemented in `load_user_factors`, `load_user_portfolios` and `prepare_data(..., user_factors_path=..., user_portfolios_path=...)`.

**Factors file** (`load_user_factors`):

- CSV or Parquet; a date column (`date`, `Date`, `month`, …), a datetime index, or a first column parseable as dates.
- Required columns after alias normalisation: `Mkt-RF` (or `MktRF`), `SMB`, `HML`, `RMW`, `CMA`, `Mom`, `RF`. Aliases are matched after stripping whitespace; a missing required factor raises `ValueError`.
- Values are assumed to be in **percent per month** and divided by 100 (`percent=True`). Dates are normalised to month-end.

**Portfolios file** (`load_user_portfolios`):

- CSV or Parquet with a date column/index and 25 numeric portfolio return columns.
- Values are in percent, divided by 100, and **converted to excess returns** by subtracting the user factor file's `RF` for the matched month.
- The resulting columns are the 25 portfolio names from the file; the study scripts iterate over `portfolios.columns` so any number of columns works for the estimation code, while the report and dashboard assume the standard 25 French portfolios.

**Macro files.** If `data/raw/VIXCLS.csv` and `data/raw/USREC.csv` are absent, the processed macro panel is written with no columns and the VIX-specific parts of Study 2 are skipped or require the user to place those FRED files in `data/raw/`. Offline factor/portfolio fallback does not fabricate macro data.

A complete offline example is covered by `tests/test_data.py::test_prepare_data_offline_user_fallback_writes_processed_and_manifest`.

## 6. Refreshing and verifying

```bash
# Verify existing raw files, rebuild processed panels and manifest (no network if raw files exist)
python -m factor_stability.data
```

To force new downloads (this changes the vintage and checksums, and extends the sample if providers have added months):

```python
from factor_stability.data import prepare_data

result = prepare_data(refresh=True)
print(result["manifest"]["sample"])
print(result["manifest"]["sources"])
```

The manifest `downloaded_year` values are derived from each raw file's modification time, which is set when the file is downloaded and preserved while the file is unchanged. Raw files are never modified by the pipeline. `data/raw/` and `data/processed/` are small enough to be kept with the repository so the empirical results can be reproduced without network access.
