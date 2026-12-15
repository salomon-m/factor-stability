"""Offline tests for French/FRED parsing, user fallbacks and provenance."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from factor_stability.data import (
    _read_zip_text,
    _to_month_end,
    load_user_factors,
    load_user_portfolios,
    parse_fred_series,
    parse_french_monthly_table,
    prepare_data,
    sha256_file,
)

FRENCH_TEXT = """Synthetic data file
This file has descriptive text.

Average Value Weighted Returns -- Monthly
  ,SMALL LoBM,ME1 BM2
196307,   1.00,  -99.99
196308,   2.50,   3.00
196309,  -1.25,   0.50

Average Value Weighted Returns -- Annual
  ,SMALL LoBM,ME1 BM2
1963,  12.0,  4.0

Copyright synthetic
"""

FRED_TEXT = """observation_date,VIXCLS
1990-01-02,17.24
1990-01-03,
1990-01-04,.
1990-01-05,18.00
"""


def test_parse_french_monthly_table_parses_values_and_missing_sentinels():
    frame = parse_french_monthly_table(
        FRENCH_TEXT, section_marker="Average Value Weighted Returns -- Monthly"
    )
    assert list(frame.columns) == ["SMALL LoBM", "ME1 BM2"]
    assert len(frame) == 3
    assert list(frame.index) == [
        pd.Timestamp("1963-07-31"),
        pd.Timestamp("1963-08-31"),
        pd.Timestamp("1963-09-30"),
    ]
    assert np.isnan(frame.loc["1963-07-31", "ME1 BM2"])
    assert frame.loc["1963-08-31", "SMALL LoBM"] == pytest.approx(2.5)
    assert frame.loc["1963-09-30", "ME1 BM2"] == pytest.approx(0.5)


def test_parse_french_monthly_table_stops_before_annual_section():
    frame = parse_french_monthly_table(FRENCH_TEXT)
    assert len(frame) == 3
    assert frame.index.max() == pd.Timestamp("1963-09-30")


def test_parse_french_monthly_table_missing_marker_raises():
    with pytest.raises(ValueError, match="Section marker not found"):
        parse_french_monthly_table(FRENCH_TEXT, section_marker="No Such Section")


def test_parse_french_monthly_table_duplicate_month_raises():
    text = "Header\n,D1,D2\n196301,1,2\n196301,3,4\n"
    with pytest.raises(ValueError, match="duplicate months"):
        parse_french_monthly_table(text)


def test_parse_fred_series_handles_blank_and_dot_missing_values():
    series = parse_fred_series(FRED_TEXT, "VIXCLS")
    assert series.name == "VIXCLS"
    assert len(series) == 4
    assert series.loc["1990-01-02"] == pytest.approx(17.24)
    assert np.isnan(series.loc["1990-01-03"])
    assert np.isnan(series.loc["1990-01-04"])
    assert series.loc["1990-01-05"] == pytest.approx(18.0)


def test_to_month_end_supports_iso_and_numeric_yyyymm():
    iso = _to_month_end(pd.Index(["2001-02-03", "2001-03-15"]))
    numeric = _to_month_end(pd.Index([200102, 200103]))
    assert list(iso) == [pd.Timestamp("2001-02-28"), pd.Timestamp("2001-03-31")]
    assert list(numeric) == list(iso)


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"factor-stability")
    assert sha256_file(path) == hashlib.sha256(b"factor-stability").hexdigest()


def test_read_zip_text_extracts_single_csv_member(tmp_path):
    import zipfile

    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.csv", "hello,world\n")
    assert _read_zip_text(path) == "hello,world\n"


def test_load_user_factors_csv_converts_percent_and_aliases(tmp_path):
    path = tmp_path / "factors.csv"
    path.write_text(
        "date,MktRF,SMB,HML,RMW,CMA,Mom,RF\n"
        "2020-01-15,1.0,0.5,-0.25,0.1,0.2,0.3,0.05\n"
        "2020-02-10,2.0,0.0,0.0,0.0,0.0,0.0,0.05\n"
    )
    frame = load_user_factors(path, percent=True)
    assert list(frame.columns) == ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]
    assert list(frame.index) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
    assert frame.loc["2020-01-31", "MktRF"] == pytest.approx(0.01)
    assert frame.loc["2020-01-31", "HML"] == pytest.approx(-0.0025)


def test_load_user_factors_parquet_without_percent_scaling(tmp_path):
    index = pd.date_range("2021-01-31", periods=4, freq="ME")
    raw = pd.DataFrame(
        {
            "Mkt-RF": [1.0, 2.0, 3.0, 4.0],
            "SMB": 0.5,
            "HML": -0.5,
            "RMW": 0.1,
            "CMA": 0.2,
            "Mom": 0.3,
            "RF": 0.05,
        },
        index=index,
    )
    path = tmp_path / "factors.parquet"
    raw.to_parquet(path)
    frame = load_user_factors(path, percent=False)
    assert frame["MktRF"].tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert list(frame.index) == list(index)


def test_load_user_factors_missing_required_column_raises(tmp_path):
    path = tmp_path / "factors.csv"
    path.write_text("date,Mkt-RF,SMB,HML,RMW,CMA,RF\n2020-01-31,1,1,1,1,1,0.1\n")
    with pytest.raises(ValueError, match="missing required factors"):
        load_user_factors(path)


def test_load_user_portfolios_subtracts_risk_free_and_validates(tmp_path):
    path = tmp_path / "portfolios.csv"
    path.write_text(
        "date,P1,P2,P3\n"
        "2020-01-31,2.0,1.0,0.0\n"
        "2020-02-29,4.0,3.0,2.0\n"
    )
    rf = pd.Series(
        [0.001, 0.002], index=pd.to_datetime(["2020-01-31", "2020-02-29"]), name="RF"
    )
    excess = load_user_portfolios(path, rf, percent=True)
    assert list(excess.columns) == ["P1", "P2", "P3"]
    assert excess.loc["2020-01-31", "P1"] == pytest.approx(0.02 - 0.001)
    assert excess.loc["2020-02-29", "P3"] == pytest.approx(0.02 - 0.002)
    with pytest.raises(ValueError, match="at least two return columns"):
        bad = tmp_path / "bad.csv"
        bad.write_text("date,P1\n2020-01-31,2.0\n")
        load_user_portfolios(bad, rf)


def test_prepare_data_offline_user_fallback_writes_processed_and_manifest(tmp_path):
    index = pd.date_range("2000-01-31", periods=24, freq="ME")
    factor_rows = pd.DataFrame(
        {
            "date": index.strftime("%Y-%m-%d"),
            "Mkt-RF": np.linspace(0.1, 2.4, 24),
            "SMB": 0.2,
            "HML": 0.3,
            "RMW": 0.1,
            "CMA": -0.1,
            "Mom": 0.5,
            "RF": 0.25,
        }
    )
    portfolio_rows = pd.DataFrame(
        {
            "date": index.strftime("%Y-%m-%d"),
            "P1": 1.0 + np.arange(24) * 0.01,
            "P2": 0.5,
            "P3": -0.2,
        }
    )
    factors_path = tmp_path / "user_factors.csv"
    portfolios_path = tmp_path / "user_portfolios.csv"
    factor_rows.to_csv(factors_path, index=False)
    portfolio_rows.to_csv(portfolios_path, index=False)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    result = prepare_data(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        user_factors_path=factors_path,
        user_portfolios_path=portfolios_path,
    )
    factors = result["factors"]
    portfolios = result["portfolios"]
    manifest = result["manifest"]
    assert len(factors) == 24 and len(portfolios) == 24
    assert factors["MktRF"].iloc[0] == pytest.approx(0.001)
    assert portfolios["P1"].iloc[0] == pytest.approx(0.01 - 0.0025)
    assert (processed_dir / "factors.parquet").exists()
    assert (processed_dir / "portfolios.parquet").exists()
    assert (processed_dir / "manifest.json").exists()
    saved_manifest = json.loads((processed_dir / "manifest.json").read_text())
    assert saved_manifest["sample"]["n_months"] == 24
    assert saved_manifest["sources"]["factors_source"]["type"] == "user_provided"
    assert saved_manifest["sources"]["factors_source"]["sha256"] == sha256_file(factors_path)
    assert saved_manifest["missing_observations"]["rows_dropped_for_incomplete_overlap"] == 0
