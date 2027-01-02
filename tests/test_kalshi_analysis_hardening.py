"""Regression tests for Kalshi analysis hardening across five modules:

- MakerReturnsByDirectionAnalysis
- WinRateByPriceAnalysis
- WinRateByTradeSizeAnalysis
- ReturnsByHourAnalysis
- MakerTakerGapOverTimeAnalysis
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis.kalshi.maker_returns_by_direction import MakerReturnsByDirectionAnalysis
from src.analysis.kalshi.maker_taker_gap_over_time import MakerTakerGapOverTimeAnalysis
from src.analysis.kalshi.returns_by_hour import ReturnsByHourAnalysis
from src.analysis.kalshi.win_rate_by_price import WinRateByPriceAnalysis
from src.analysis.kalshi.win_rate_by_trade_size import WinRateByTradeSizeAnalysis


def _write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _make_trades(rows: list[dict], *, created_time_dtype: str = "datetime64[ns]") -> pd.DataFrame:
    defaults = {
        "trade_id": "t1",
        "ticker": "MKT-1",
        "count": 10,
        "yes_price": 50,
        "no_price": 50,
        "taker_side": "yes",
        "created_time": pd.Timestamp("2025-01-01 12:00:00"),
        "_fetched_at": pd.Timestamp("2025-01-01 12:00:00"),
    }
    df = pd.DataFrame([{**defaults, **row} for row in rows], columns=list(defaults.keys()))
    if created_time_dtype != "datetime64[ns]":
        df["created_time"] = df["created_time"].astype(created_time_dtype)
    return df


def _make_markets(rows: list[dict] | None = None) -> pd.DataFrame:
    cols = ["ticker", "status", "result", "volume", "event_ticker"]
    if rows is None:
        rows = [{"ticker": "MKT-1", "status": "finalized", "result": "yes", "volume": 1000, "event_ticker": "EVT-1"}]
    return pd.DataFrame(rows, columns=cols)


ALL_FIVE_ANALYSES = [
    MakerReturnsByDirectionAnalysis,
    WinRateByPriceAnalysis,
    WinRateByTradeSizeAnalysis,
    ReturnsByHourAnalysis,
    MakerTakerGapOverTimeAnalysis,
]


@pytest.mark.parametrize("cls", ALL_FIVE_ANALYSES, ids=lambda c: c.__name__)
def test_all_five_handle_missing_dirs_and_single_quote_paths(cls, tmp_path: Path):
    # Missing directories must not raise duckdb.IOException
    out_missing = cls(
        trades_dir=tmp_path / "missing_trades",
        markets_dir=tmp_path / "missing_markets",
    ).run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []
    json.dumps(out_missing.chart.data, allow_nan=False)

    # Single-quote directory paths must not raise duckdb.ParserException
    base = tmp_path / f"dana's {cls.__name__}"
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    _write_parquet(
        trades_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 40, "no_price": 60, "taker_side": "yes", "count": 5}]),
    )
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    out_quoted = cls(trades_dir=trades_dir, markets_dir=markets_dir).run()
    plt.close(out_quoted.figure)
    json.dumps(out_quoted.chart.data, allow_nan=False)


def test_maker_returns_by_direction_empty_and_single_sided_figure(tmp_path: Path):
    # Direct empty object-dtype DataFrame must not crash _create_figure in fill_between
    empty_obj = pd.DataFrame(columns=["price", "yes_excess", "no_excess"])
    fig = MakerReturnsByDirectionAnalysis()._create_figure(empty_obj)
    plt.close(fig)
    assert MakerReturnsByDirectionAnalysis()._create_chart(empty_obj).data == []

    # Empty 0-row parquet returns typed numeric columns
    trades_dir = tmp_path / "empty_t"
    markets_dir = tmp_path / "empty_m"
    _write_parquet(trades_dir / "trades.parquet", _make_trades([]))
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    out = MakerReturnsByDirectionAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        assert out.data.empty
        assert pd.api.types.is_numeric_dtype(out.data["yes_excess"])
        assert pd.api.types.is_numeric_dtype(out.data["no_excess"])
        assert out.chart.data == []
    finally:
        plt.close(out.figure)

    # Single-sided YES positions (taker_side='no' only) render cleanly and emit strict JSON
    t_single = tmp_path / "single_t"
    _write_parquet(
        t_single / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 30, "no_price": 70, "taker_side": "no", "count": 5}]),
    )
    out_single = MakerReturnsByDirectionAnalysis(trades_dir=t_single, markets_dir=markets_dir).run()
    try:
        assert list(out_single.data["price"]) == [30]
        assert pd.isna(out_single.data.iloc[0]["no_excess"])
        json.dumps(out_single.chart.data, allow_nan=False)
        assert out_single.chart.data == [{"price": 30, "Maker bought YES": 70.0, "Maker bought NO": None}]
    finally:
        plt.close(out_single.figure)


def test_win_rate_by_price_excludes_null_prices_and_handles_empty_figure(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    trades = _make_trades(
        [
            {"trade_id": "t1", "yes_price": 40, "no_price": 60, "taker_side": "yes", "count": 5},
            {"trade_id": "t2", "yes_price": None, "no_price": None, "taker_side": "yes", "count": 5},
        ]
    )
    _write_parquet(trades_dir / "trades.parquet", trades)
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    out = WinRateByPriceAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        assert list(out.data["price"]) == [40, 60]
        json.dumps(out.chart.data, allow_nan=False)
        assert [row["price"] for row in out.chart.data] == [40, 60]
    finally:
        plt.close(out.figure)

    # Direct empty DataFrame to _create_figure and _create_chart
    empty_df = pd.DataFrame(columns=["price", "win_rate"])
    fig = WinRateByPriceAnalysis()._create_figure(empty_df)
    plt.close(fig)
    assert WinRateByPriceAnalysis()._create_chart(empty_df).data == []


def test_win_rate_by_trade_size_handles_below_threshold_empty_bins_without_log_crash(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"

    # Only 5 trades (< HAVING COUNT(*) >= 10) -> 0 bins
    trades = _make_trades(
        [{"trade_id": f"t{i}", "yes_price": 50, "no_price": 50, "taker_side": "yes", "count": 10} for i in range(5)]
    )
    _write_parquet(trades_dir / "trades.parquet", trades)
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    # On main, ax.set_xscale("log") + tight_layout raises ValueError on empty data
    out = WinRateByTradeSizeAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        assert out.data.empty
        assert out.chart.data == []
        json.dumps(out.chart.data, allow_nan=False)
    finally:
        plt.close(out.figure)

    # Direct empty object-dtype DataFrame to _create_figure and NaN chart safety
    empty_obj = pd.DataFrame(columns=["trade_size_bin", "excess_win_rate", "ci_lower", "ci_upper"])
    fig = WinRateByTradeSizeAnalysis()._create_figure(empty_obj)
    plt.close(fig)

    nan_df = pd.DataFrame(
        [
            {
                "trade_size_bin": 10.0,
                "excess_win_rate": 0.05,
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
            }
        ]
    )
    chart = WinRateByTradeSizeAnalysis()._create_chart(nan_df)
    json.dumps(chart.data, allow_nan=False)
    assert chart.data == [{"trade_size": 10.0, "Excess Win Rate": 5.0, "95% CI Lower": None, "95% CI Upper": None}]


def test_returns_by_hour_handles_null_and_untyped_timestamps_and_keeps_single_trade_var_nan(tmp_path: Path):
    markets_dir = tmp_path / "markets"
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    # 1. Mixed valid timestamp + NaT must not produce a NULL hour group that crashes int(row["hour_et"])
    mixed_dir = tmp_path / "mixed_trades"
    _write_parquet(
        mixed_dir / "trades.parquet",
        _make_trades(
            [
                {
                    "trade_id": "t1",
                    "yes_price": 40,
                    "no_price": 60,
                    "created_time": pd.Timestamp("2025-01-01 14:00:00"),
                },
                {"trade_id": "t2", "yes_price": 50, "no_price": 50, "created_time": None},
            ]
        ),
    )
    out_mixed = ReturnsByHourAnalysis(trades_dir=mixed_dir, markets_dir=markets_dir).run()
    try:
        assert list(out_mixed.data["hour_et"]) == [14]
        assert out_mixed.data.iloc[0]["n_trades"] == 1
        # Statistical rigor: single-trade sample variance (VAR_SAMP) must remain NaN, not 0
        assert pd.isna(out_mixed.data.iloc[0]["var_excess"])
        assert pd.isna(out_mixed.data.iloc[0]["se"])
        assert pd.isna(out_mixed.data.iloc[0]["ci_lower"])
        assert pd.isna(out_mixed.data.iloc[0]["ci_upper"])
        assert out_mixed.data.iloc[0]["excess_return"] == pytest.approx(0.6)
        json.dumps(out_mixed.chart.data, allow_nan=False)
        assert out_mixed.chart.data == [{"hour": 14, "Excess Return": 60.0}]
    finally:
        plt.close(out_mixed.figure)

    # 2. All-NULL / untyped created_time parquet must not raise DuckDB BinderException
    null_ts_dir = tmp_path / "null_ts_trades"
    _write_parquet(
        null_ts_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "created_time": None}]),
    )
    out_null = ReturnsByHourAnalysis(trades_dir=null_ts_dir, markets_dir=markets_dir).run()
    try:
        assert out_null.data.empty
        assert out_null.chart.data == []
    finally:
        plt.close(out_null.figure)


def test_maker_taker_gap_over_time_handles_null_timestamps_and_empty_figure(tmp_path: Path):
    markets_dir = tmp_path / "markets"
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    # 1. All-NULL / untyped created_time parquet must not raise DuckDB BinderException
    null_ts_dir = tmp_path / "null_ts_trades"
    _write_parquet(
        null_ts_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "created_time": None}]),
    )
    out_null = MakerTakerGapOverTimeAnalysis(trades_dir=null_ts_dir, markets_dir=markets_dir).run()
    try:
        assert out_null.data.empty
        assert out_null.chart.data == []
        json.dumps(out_null.chart.data, allow_nan=False)
    finally:
        plt.close(out_null.figure)

    # 2. Direct empty object-dtype DataFrame to _create_figure must not raise TypeError
    empty_obj = pd.DataFrame(columns=["quarter", "excess_return_taker", "excess_return_maker", "volume_usd_taker"])
    fig = MakerTakerGapOverTimeAnalysis()._create_figure(empty_obj)
    plt.close(fig)
    assert MakerTakerGapOverTimeAnalysis()._create_chart(empty_obj).data == []
