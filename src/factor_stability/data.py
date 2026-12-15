"""Data acquisition, parsing and reproducible preprocessing.

The empirical part of the project uses the Kenneth R. French Data Library
(monthly US equity factor returns and 25 size/book-to-market portfolio returns)
and two public FRED series (VIX and the NBER recession indicator).  Raw files
are preserved unchanged under ``data/raw``; parsed and aligned monthly panels
are written to ``data/processed`` together with a provenance manifest.

Nothing in this module fabricates observations.  Missing values flagged by the
original providers (``-99.99`` and ``-999`` in French files, blank or ``.`` in
FRED files) are converted to ``NaN`` and recorded in the manifest.  A user can
bypass the downloads by supplying wide-format factor and portfolio CSV or
Parquet files via ``prepare_data(user_factors_path=..., user_portfolios_path=...)``.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FRENCH_BASE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
)

FRENCH_DATASETS: dict[str, dict[str, str]] = {
    "ff5": {
        "zip": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "url": FRENCH_BASE_URL + "F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "description": "Fama-French five factors plus market excess return and one-month T-bill",
    },
    "ff3": {
        "zip": "F-F_Research_Data_Factors_CSV.zip",
        "url": FRENCH_BASE_URL + "F-F_Research_Data_Factors_CSV.zip",
        "description": "Fama-French three-factor file (kept for provenance cross-checks)",
    },
    "mom": {
        "zip": "F-F_Momentum_Factor_CSV.zip",
        "url": FRENCH_BASE_URL + "F-F_Momentum_Factor_CSV.zip",
        "description": "Momentum factor (used in forecasting predictors and robustness extension)",
    },
    "portfolios25": {
        "zip": "25_Portfolios_5x5_CSV.zip",
        "url": FRENCH_BASE_URL + "25_Portfolios_5x5_CSV.zip",
        "description": "25 value-weighted portfolios formed on size and book-to-market",
    },
}

FRED_SERIES: dict[str, dict[str, str]] = {
    "VIXCLS": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
        "description": "CBOE Volatility Index: VIX, daily close (FRED series VIXCLS)",
    },
    "USREC": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC",
        "description": "NBER based recession indicator (FRED series USREC)",
    },
}

FACTOR_COLUMN_MAP = {
    "Mkt-RF": "MktRF",
    "MktRF": "MktRF",
    "SMB": "SMB",
    "HML": "HML",
    "RMW": "RMW",
    "CMA": "CMA",
    "Mom": "Mom",
    "Mom ": "Mom",
    "MOM": "Mom",
    "RF": "RF",
}
FACTOR_ORDER = ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]
REQUIRED_USER_FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]
MISSING_TOKENS = {"", "-99.99", "-999", "-999.0", "-99.99%", ".", "NA", "N/A", "nan", "NaN"}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path, timeout: int = 120) -> None:
    """Download ``url`` to ``target`` atomically, giving a clear error on failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "factor-stability/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as handle:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
        tmp.replace(target)
    except Exception as exc:  # pragma: no cover - network failure path
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Could not download {url}. Place the file manually at {target} or pass "
            "user-provided CSV/Parquet files to prepare_data()."
        ) from exc


def fetch_raw_data(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
) -> dict[str, Path]:
    """Ensure all raw source files exist locally and return their paths."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, spec in FRENCH_DATASETS.items():
        target = raw_dir / spec["zip"]
        if refresh or not target.exists() or target.stat().st_size == 0:
            _download(spec["url"], target)
        paths[key] = target
    for key, spec in FRED_SERIES.items():
        target = raw_dir / f"{key}.csv"
        if refresh or not target.exists() or target.stat().st_size == 0:
            _download(spec["url"], target)
        paths[key] = target
    return paths


def _read_zip_text(zip_path: str | Path) -> str:
    """Read the single CSV text member of a French Data Library zip archive."""
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"No CSV member found inside {zip_path}")
        return archive.read(members[0]).decode("latin-1")


def _empty_to_missing(value: str) -> float:
    stripped = value.strip()
    if stripped in MISSING_TOKENS or float_safe(stripped) in {-99.99, -999.0}:
        return np.nan
    return float(stripped.replace(",", ""))


def float_safe(value: str) -> float:
    """Parse a float, returning NaN for blank/unparseable tokens."""
    try:
        return float(value)
    except ValueError:
        return np.nan


def parse_french_monthly_table(
    text: str,
    section_marker: str | None = None,
) -> pd.DataFrame:
    """Parse a monthly table from a Kenneth French CSV file.

    Parameters
    ----------
    text:
        Full decoded contents of a French CSV file.
    section_marker:
        Optional exact section heading such as
        ``"Average Value Weighted Returns -- Monthly"``.  When provided, the
        parser only looks for the header after this marker.  When omitted, the
        first header followed by a six-digit ``YYYYMM`` data row is used.

    Returns
    -------
    pandas.DataFrame
        Monthly observations indexed by month-end dates, with numeric columns
        and provider missing-value sentinels converted to ``NaN``.
    """
    lines = text.splitlines()
    start = 0
    if section_marker is not None:
        matches = [i for i, line in enumerate(lines) if line.strip() == section_marker]
        if not matches:
            raise ValueError(f"Section marker not found: {section_marker!r}")
        start = matches[0] + 1

    header_idx: int | None = None
    for i in range(start, len(lines) - 1):
        line = lines[i].strip()
        nxt = lines[i + 1].strip()
        if not line.startswith(","):
            continue
        first_next = nxt.split(",")[0].strip() if nxt else ""
        if re.fullmatch(r"\d{6}", first_next):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not locate a monthly French table header")

    header_parts = [part.strip() for part in lines[header_idx].split(",")]
    columns = [part for part in header_parts[1:] if part]
    if not columns:
        raise ValueError("French table header contains no columns")
    if len(set(columns)) != len(columns):
        raise ValueError(f"Duplicate column names in French table: {columns}")

    records: list[list[Any]] = []
    dates: list[pd.Timestamp] = []
    for raw_line in lines[header_idx + 1 :]:
        stripped = raw_line.strip()
        if not stripped:
            break
        parts = [part.strip() for part in raw_line.split(",")]
        key = parts[0]
        if not re.fullmatch(r"\d{6}", key):
            break
        values = parts[1 : 1 + len(columns)]
        if len(values) < len(columns):
            values = values + [""] * (len(columns) - len(values))
        try:
            parsed = [_empty_to_missing(value) for value in values]
        except ValueError as exc:
            raise ValueError(f"Non-numeric value in row {key!r}: {raw_line!r}") from exc
        dates.append(pd.Period(key, freq="M").to_timestamp(how="end").normalize())
        records.append(parsed)

    if not dates:
        raise ValueError("French monthly table has no data rows")
    index = pd.DatetimeIndex(dates, name="date")
    if index.has_duplicates:
        raise ValueError("French monthly table contains duplicate months")
    frame = pd.DataFrame(records, columns=columns, index=index, dtype=float)
    return frame.sort_index()


def parse_fred_series(text: str, series_id: str) -> pd.Series:
    """Parse a ``fredgraph.csv`` download into a dated float Series."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"FRED series {series_id} is empty")
    header = [part.strip() for part in lines[0].split(",")]
    if len(header) < 2:
        raise ValueError(f"Unexpected FRED header for {series_id}: {lines[0]!r}")
    dates: list[pd.Timestamp] = []
    values: list[float] = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        date_text = parts[0].strip()
        value_text = parts[1].strip()
        if not date_text:
            continue
        dates.append(pd.Timestamp(date_text))
        if value_text in {"", "."}:
            values.append(np.nan)
        else:
            values.append(float(value_text))
    series = pd.Series(values, index=pd.DatetimeIndex(dates), name=series_id, dtype=float)
    series = series.sort_index()
    if series.index.has_duplicates:
        raise ValueError(f"FRED series {series_id} has duplicate dates")
    return series


def _to_month_end(index: pd.Index) -> pd.DatetimeIndex:
    values = pd.Series(index)
    non_missing = values.dropna()
    as_text = non_missing.astype(str).str.strip()
    if len(non_missing) > 0 and as_text.str.fullmatch(r"\d{6}").all():
        period = pd.PeriodIndex(as_text, freq="M")
        return period.to_timestamp(how="end").normalize()
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    return idx.to_period("M").to_timestamp(how="end").normalize()


def load_user_factors(path: str | Path, percent: bool = True) -> pd.DataFrame:
    """Load user-provided wide factor returns from CSV or Parquet.

    The file must contain a date column/index and columns named ``Mkt-RF``,
    ``SMB``, ``HML``, ``RMW``, ``CMA``, ``Mom`` and ``RF``.  Values in percent
    per month are divided by 100 when ``percent=True``.
    """
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("User factor file must be .csv or .parquet")
    if frame.empty:
        raise ValueError("User factor file is empty")

    date_col = None
    for candidate in ("date", "Date", "DATE", "month", "Month", "Unnamed: 0", ""):
        if candidate in frame.columns:
            date_col = candidate
            break
    if date_col is not None:
        dates = frame[date_col]
        frame = frame.drop(columns=[date_col])
    elif isinstance(frame.index, pd.DatetimeIndex):
        dates = frame.index
    else:
        first = frame.columns[0]
        try:
            parsed_first = pd.to_datetime(frame[first])
        except Exception as exc:
            raise ValueError("Could not identify a date column in user factor file") from exc
        if parsed_first.notna().mean() > 0.9:
            dates = frame[first]
            frame = frame.drop(columns=[first])
        else:
            raise ValueError("Could not identify a date column in user factor file")

    canonical_columns = ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]
    alias_to_canonical: dict[str, str] = {}
    for column in frame.columns:
        stripped = str(column).strip()
        canonical = FACTOR_COLUMN_MAP.get(stripped)
        if canonical is not None and canonical not in alias_to_canonical:
            alias_to_canonical[canonical] = column
    missing_canonical = [col for col in canonical_columns if col not in alias_to_canonical]
    if missing_canonical:
        raise ValueError(
            f"User factor file is missing required factors: {missing_canonical} "
            "(expected Mkt-RF, SMB, HML, RMW, CMA, Mom, RF)"
        )
    frame = frame[[alias_to_canonical[col] for col in canonical_columns]].copy()
    frame.columns = canonical_columns
    frame.index = _to_month_end(pd.Series(dates).values)
    frame.index.name = "date"
    if frame.index.has_duplicates:
        raise ValueError("User factor file contains duplicate months")
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if percent:
        frame = frame / 100.0
    frame = frame.sort_index()
    return frame


def load_user_portfolios(
    path: str | Path,
    risk_free: pd.Series,
    percent: bool = True,
) -> pd.DataFrame:
    """Load user-provided wide portfolio returns and convert them to excess returns."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("User portfolio file must be .csv or .parquet")
    if frame.empty:
        raise ValueError("User portfolio file is empty")

    date_col = None
    for candidate in ("date", "Date", "DATE", "month", "Month", "Unnamed: 0", ""):
        if candidate in frame.columns:
            date_col = candidate
            break
    if date_col is not None:
        dates = _to_month_end(frame[date_col])
        frame = frame.drop(columns=[date_col])
    elif isinstance(frame.index, pd.DatetimeIndex):
        dates = _to_month_end(frame.index)
    else:
        first = frame.columns[0]
        try:
            parsed_first = pd.to_datetime(frame[first])
        except Exception as exc:
            raise ValueError("Could not identify a date column in user portfolio file") from exc
        if parsed_first.notna().mean() > 0.9:
            dates = _to_month_end(frame[first])
            frame = frame.drop(columns=[first])
        else:
            raise ValueError("Could not identify a date column in user portfolio file")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.shape[1] < 2:
        raise ValueError("User portfolio file must contain at least two return columns")
    result = numeric.copy()
    result.index = pd.DatetimeIndex(dates, name="date")
    if result.index.has_duplicates:
        raise ValueError("User portfolio file contains duplicate months")
    if percent:
        result = result / 100.0
    rf = risk_free.copy()
    rf.index = _to_month_end(rf.index)
    result = result.sub(rf.reindex(result.index), axis=0)
    result = result.sort_index()
    result.columns = [str(col).strip() for col in result.columns]
    return result


def _process_factors(factors_raw: pd.DataFrame, momentum_raw: pd.Series | None) -> pd.DataFrame:
    ff5 = factors_raw.copy()
    ff5.columns = [col.strip() for col in ff5.columns]
    required = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    missing = [col for col in required if col not in ff5.columns]
    if missing:
        raise ValueError(f"Five-factor file is missing columns: {missing}")
    factors = ff5[required].copy()
    factors.columns = ["MktRF", "SMB", "HML", "RMW", "CMA", "RF"]
    if momentum_raw is not None:
        mom = momentum_raw.copy()
        mom.columns = [str(col).strip() for col in mom.columns]
        if mom.shape[1] != 1:
            raise ValueError("Momentum file must contain one monthly series")
        mom_col = mom.iloc[:, 0]
        mom_col.name = "Mom"
        factors = factors.join(mom_col, how="inner")
    else:  # pragma: no cover - only used with malformed user input
        factors["Mom"] = np.nan
    factors = factors[FACTOR_ORDER]
    factors = factors / 100.0
    factors = factors.sort_index()
    return factors


def prepare_data(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    user_factors_path: str | Path | None = None,
    user_portfolios_path: str | Path | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Build the processed monthly panels and provenance manifest.

    Returns a dictionary with keys ``factors``, ``portfolios``, ``macro`` and
    ``manifest``.  Processed data are also written as Parquet files.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    generated_year = datetime.now(timezone.utc).strftime("%Y")
    provenance: dict[str, Any] = {}

    if user_factors_path is not None:
        factors = load_user_factors(user_factors_path, percent=True)
        provenance["factors_source"] = {
            "type": "user_provided",
            "path": str(user_factors_path),
            "sha256": sha256_file(user_factors_path),
        }
    else:
        raw_paths = fetch_raw_data(raw_dir, refresh=refresh)
        for key, spec in FRENCH_DATASETS.items():
            path = raw_paths[key]
            provenance[path.name] = {
                "source": "Kenneth R. French Data Library",
                "url": spec["url"],
                "description": spec["description"],
                "path": f"data/raw/{path.name}",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "downloaded_year": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y"),
            }
        ff5_raw = parse_french_monthly_table(_read_zip_text(raw_paths["ff5"]))
        mom_raw = parse_french_monthly_table(_read_zip_text(raw_paths["mom"]))
        factors = _process_factors(ff5_raw, mom_raw)
        provenance["factors_source"] = {"type": "kenneth_french", "files": ["F-F_Research_Data_5_Factors_2x3_CSV.zip", "F-F_Momentum_Factor_CSV.zip"]}

    if user_portfolios_path is not None:
        rf = factors["RF"]
        portfolios = load_user_portfolios(user_portfolios_path, rf, percent=True)
        provenance["portfolios_source"] = {
            "type": "user_provided",
            "path": str(user_portfolios_path),
            "sha256": sha256_file(user_portfolios_path),
        }
    else:
        if user_factors_path is not None:
            raw_paths = fetch_raw_data(raw_dir, refresh=refresh)
        portfolios_raw = parse_french_monthly_table(
            _read_zip_text(raw_paths["portfolios25"]),
            section_marker="Average Value Weighted Returns -- Monthly",
        )
        if portfolios_raw.shape[1] != 25:
            raise ValueError(f"Expected 25 portfolios, found {portfolios_raw.shape[1]}")
        portfolios = portfolios_raw / 100.0
        rf = factors["RF"].reindex(portfolios.index)
        portfolios = portfolios.sub(rf, axis=0)
        for key in ("ff5", "portfolios25", "ff3", "mom"):
            path = raw_paths[key]
            if path.name not in provenance:
                spec = FRENCH_DATASETS[key]
                provenance[path.name] = {
                    "source": "Kenneth R. French Data Library",
                    "url": spec["url"],
                    "description": spec["description"],
                    "path": f"data/raw/{path.name}",
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "downloaded_year": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y"),
                }
        provenance["portfolios_source"] = {"type": "kenneth_french", "files": ["25_Portfolios_5x5_CSV.zip"]}

    # Record missing values on the common raw calendar before any row selection.
    common_index = factors.index.intersection(portfolios.index)
    common_index = common_index[common_index.notna()]
    factor_missing = factors.reindex(common_index).isna().sum().astype(int).to_dict()
    portfolio_missing = portfolios.reindex(common_index).isna().sum().astype(int).to_dict()
    portfolios.columns = [str(col).strip() for col in portfolios.columns]
    complete_mask = (
        factors.reindex(common_index).notna().all(axis=1)
        & portfolios.reindex(common_index).notna().all(axis=1)
    )
    dropped_dates = common_index[~complete_mask]
    clean_index = common_index[complete_mask]
    if len(clean_index) == 0:
        raise ValueError("No complete overlapping months between factors and portfolios")
    factors = factors.reindex(clean_index).sort_index()
    portfolios = portfolios.reindex(clean_index).sort_index()
    factors.index.name = "date"
    portfolios.index.name = "date"

    # Macro panel (optional if user supplies offline factors without FRED files).
    macro = pd.DataFrame(index=clean_index)
    macro.index.name = "date"
    macro_missing: dict[str, int] = {}
    raw_paths = raw_paths if "raw_paths" in locals() else {}
    vix_raw_path = Path(raw_paths.get("VIXCLS", raw_dir / "VIXCLS.csv"))
    usrec_raw_path = Path(raw_paths.get("USREC", raw_dir / "USREC.csv"))
    if vix_raw_path.exists():
        vix_daily = parse_fred_series(vix_raw_path.read_text(), "VIXCLS")
        month_index = vix_daily.index.to_period("M").to_timestamp(how="end").normalize()
        grouped = vix_daily.groupby(month_index)
        vix_mean = grouped.mean()
        vix_last = grouped.apply(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
        macro["VIX_mean"] = vix_mean.reindex(clean_index)
        macro["VIX_last"] = vix_last.reindex(clean_index)
        provenance[vix_raw_path.name] = {
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": FRED_SERIES["VIXCLS"]["url"],
            "description": FRED_SERIES["VIXCLS"]["description"],
            "path": f"data/raw/{vix_raw_path.name}",
            "sha256": sha256_file(vix_raw_path),
            "bytes": vix_raw_path.stat().st_size,
            "downloaded_year": datetime.fromtimestamp(vix_raw_path.stat().st_mtime, tz=timezone.utc).strftime("%Y"),
        }
    if usrec_raw_path.exists():
        usrec = parse_fred_series(usrec_raw_path.read_text(), "USREC")
        usrec.index = _to_month_end(usrec.index)
        macro["Recession"] = usrec.reindex(clean_index)
        provenance[usrec_raw_path.name] = {
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": FRED_SERIES["USREC"]["url"],
            "description": FRED_SERIES["USREC"]["description"],
            "path": f"data/raw/{usrec_raw_path.name}",
            "sha256": sha256_file(usrec_raw_path),
            "bytes": usrec_raw_path.stat().st_size,
            "downloaded_year": datetime.fromtimestamp(usrec_raw_path.stat().st_mtime, tz=timezone.utc).strftime("%Y"),
        }
    for col in macro.columns:
        macro_missing[col] = int(macro[col].isna().sum())

    factors.to_parquet(processed_dir / "factors.parquet")
    portfolios.to_parquet(processed_dir / "portfolios.parquet")
    macro.to_parquet(processed_dir / "macro.parquet")

    manifest: dict[str, Any] = {
        "generated_year": generated_year,
        "sources": provenance,
        "sample": {
            "start": factors.index.min().strftime("%Y-%m-%d"),
            "end": factors.index.max().strftime("%Y-%m-%d"),
            "n_months": int(len(factors)),
            "frequency": "monthly",
            "observation_timing": "month-end; returns are for the named calendar month",
            "units": "decimal monthly returns (raw percent values divided by 100)",
        },
        "data_frames": {
            "factors": {
                "file": "data/processed/factors.parquet",
                "columns": list(factors.columns),
                "description": "US equity factor returns and risk-free rate; MktRF, SMB, HML, RMW, CMA, Mom, RF",
            },
            "portfolios": {
                "file": "data/processed/portfolios.parquet",
                "columns": list(portfolios.columns),
                "description": "25 value-weighted size/book-to-market portfolio excess returns (portfolio return minus RF)",
            },
            "macro": {
                "file": "data/processed/macro.parquet",
                "columns": list(macro.columns),
                "description": "VIX monthly mean/last and NBER recession indicator aligned to the factor calendar",
            },
        },
        "transformations": [
            "French monthly percent returns divided by 100 to decimal returns.",
            "Portfolio excess returns = portfolio value-weighted monthly return minus the one-month T-bill RF from the five-factor file.",
            "Momentum joined by month-end date to the five-factor panel.",
            "VIX daily closes aggregated to monthly mean and last available daily close within each month; missing holiday quotes ignored by group operations.",
            "USREC monthly indicator mapped to month-end and aligned to the factor calendar.",
            f"Rows with any missing factor or portfolio observation removed after recording missing counts ({len(dropped_dates)} rows dropped).",
        ],
        "missing_observations": {
            "factors_on_common_calendar": factor_missing,
            "portfolios_on_common_calendar": portfolio_missing,
            "macro_on_sample": macro_missing,
            "rows_dropped_for_incomplete_overlap": int(len(dropped_dates)),
            "dropped_months": [d.strftime("%Y-%m") for d in dropped_dates[:24]],
        },
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"factors": factors, "portfolios": portfolios, "macro": macro, "manifest": manifest}


def load_processed(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the three processed Parquet panels."""
    processed_dir = Path(processed_dir)
    return {
        "factors": pd.read_parquet(processed_dir / "factors.parquet"),
        "portfolios": pd.read_parquet(processed_dir / "portfolios.parquet"),
        "macro": pd.read_parquet(processed_dir / "macro.parquet"),
    }


def load_manifest(processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> dict[str, Any]:
    """Load the processed-data provenance manifest."""
    path = Path(processed_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"No manifest found at {path}; run prepare_data() first")
    return json.loads(path.read_text())


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    result = prepare_data()
    sample = result["manifest"]["sample"]
    print(f"Prepared {sample['n_months']} months: {sample['start']} to {sample['end']}")
    (DEFAULT_PROCESSED_DIR / "manifest.json").write_text(json.dumps(result["manifest"], indent=2))
