"""Regression tests for Kalshi trade_size_by_role and maker_win_rate_by_direction analyses."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis.kalshi.maker_win_rate_by_direction import MakerWinRateByDirectionAnalysis
from src.analysis.kalshi.trade_size_by_role import TradeSizeByRoleAnalysis


def _write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _make_trades(rows: list[dict]) -> pd.DataFrame:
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
    return pd.DataFrame([{**defaults, **row} for row in rows], columns=list(defaults.keys()))


def _make_markets(rows: list[dict] | None = None) -> pd.DataFrame:
    cols = ["ticker", "status", "result", "volume", "event_ticker"]
    if rows is None:
        rows = [{"ticker": "MKT-1", "status": "finalized", "result": "yes", "volume": 1000, "event_ticker": "EVT-1"}]
    return pd.DataFrame(rows, columns=cols)


def test_trade_size_zero_settled_trades_returns_empty_without_nan(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"

    # Trades exist, but no finalized yes/no markets match
    _write_parquet(trades_dir / "trades.parquet", _make_trades([{"trade_id": "t1"}]))
    _write_parquet(
        markets_dir / "markets.parquet",
        _make_markets([{"ticker": "MKT-1", "status": "active", "result": "", "volume": 0}]),
    )

    output = TradeSizeByRoleAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        assert output.data.empty
        assert output.chart.data == []
        json.dumps(output.chart.data, allow_nan=False)

        annotations = [t.get_text() for t in output.figure.axes[0].texts]
        assert all("nan" not in text.lower() for text in annotations)
    finally:
        plt.close(output.figure)


def test_trade_size_figure_and_chart_handle_empty_single_role_and_nan_rows(tmp_path: Path):
    analysis = TradeSizeByRoleAnalysis()

    # Direct empty DataFrame with object dtype
    empty_df = pd.DataFrame(columns=["role", "mean_trade_size", "median_trade_size"])
    fig_empty = analysis._create_figure(empty_df)
    try:
        assert [t.get_text() for t in fig_empty.axes[0].texts] == []
    finally:
        plt.close(fig_empty)
    assert analysis._create_chart(empty_df).data == []

    # Direct single-role DataFrame (missing 'maker')
    single_df = pd.DataFrame([{"role": "taker", "mean_trade_size": 25.0, "median_trade_size": 15.0}])
    fig_single = analysis._create_figure(single_df)
    try:
        labels = [t.get_text() for t in fig_single.axes[0].texts]
        assert labels == ["$25", "$15"]
    finally:
        plt.close(fig_single)
    single_chart = analysis._create_chart(single_df)
    assert single_chart.data == [{"role": "Taker", "Mean": 25.0, "Median": 15.0}]
    json.dumps(single_chart.data, allow_nan=False)

    # Direct row with NaN values must not draw "$nan" or emit NaN in JSON
    nan_df = pd.DataFrame(
        [
            {"role": "taker", "mean_trade_size": float("nan"), "median_trade_size": float("nan")},
            {"role": "maker", "mean_trade_size": 40.0, "median_trade_size": 20.0},
        ]
    )
    fig_nan = analysis._create_figure(nan_df)
    try:
        labels = [t.get_text() for t in fig_nan.axes[0].texts]
        assert labels == ["$40", "$20"]
    finally:
        plt.close(fig_nan)
    nan_chart = analysis._create_chart(nan_df)
    json.dumps(nan_chart.data, allow_nan=False)


def test_trade_size_missing_empty_and_single_quote_paths(tmp_path: Path):
    # Missing directories
    out_missing = TradeSizeByRoleAnalysis(
        trades_dir=tmp_path / "missing_trades",
        markets_dir=tmp_path / "missing_markets",
    ).run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []

    # Empty existing directories (no parquet files)
    empty_t = tmp_path / "empty_t"
    empty_m = tmp_path / "empty_m"
    empty_t.mkdir()
    empty_m.mkdir()
    out_empty = TradeSizeByRoleAnalysis(trades_dir=empty_t, markets_dir=empty_m).run()
    plt.close(out_empty.figure)
    assert out_empty.data.empty
    assert out_empty.chart.data == []

    # Single-quote directory paths with valid settled trades
    base = tmp_path / "bob's trade size"
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    _write_parquet(
        trades_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 30, "no_price": 70, "taker_side": "yes", "count": 10}]),
    )
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    out_quoted = TradeSizeByRoleAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        by_role = out_quoted.data.set_index("role")
        assert by_role.loc["taker", "mean_trade_size"] == pytest.approx(3.0)
        assert by_role.loc["maker", "mean_trade_size"] == pytest.approx(7.0)
        assert by_role.loc["taker", "n_trades"] == 1
        assert by_role.loc["maker", "n_trades"] == 1
        json.dumps(out_quoted.chart.data, allow_nan=False)
    finally:
        plt.close(out_quoted.figure)


def test_maker_win_rate_excludes_zero_contract_prices_and_avoids_nan(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"

    trades = _make_trades(
        [
            # Maker bought YES at 20c with 10 contracts (wins -> 100% win rate)
            {"trade_id": "t1", "yes_price": 20, "no_price": 80, "taker_side": "no", "count": 10},
            # Maker bought YES at 50c with 0 contracts -> SUM(contracts) == 0, must be excluded
            {"trade_id": "t2", "yes_price": 50, "no_price": 50, "taker_side": "no", "count": 0},
        ]
    )
    _write_parquet(trades_dir / "trades.parquet", trades)
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    output = MakerWinRateByDirectionAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        df = output.data
        assert list(df["price"]) == [20]
        assert df.iloc[0]["yes_win_rate"] == pytest.approx(1.0)
        assert df.iloc[0]["yes_mispricing"] == pytest.approx(0.8)
        assert df.iloc[0]["yes_contracts"] == 10

        json.dumps(output.chart.data, allow_nan=False)
        assert len(output.chart.data) == 1
        assert output.chart.data[0]["price"] == 20
        assert output.chart.data[0]["Maker bought YES"] == pytest.approx(100.0)
        assert output.chart.data[0]["Maker bought NO"] is None
    finally:
        plt.close(output.figure)


def test_maker_win_rate_missing_empty_single_quote_and_single_sided(tmp_path: Path):
    # Missing directories
    out_missing = MakerWinRateByDirectionAnalysis(
        trades_dir=tmp_path / "no_trades",
        markets_dir=tmp_path / "no_markets",
    ).run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []

    # Empty 0-row parquet files
    empty_t = tmp_path / "empty_trades"
    empty_m = tmp_path / "empty_markets"
    _write_parquet(empty_t / "trades.parquet", _make_trades([]))
    _write_parquet(empty_m / "markets.parquet", _make_markets([]))
    out_empty = MakerWinRateByDirectionAnalysis(trades_dir=empty_t, markets_dir=empty_m).run()
    plt.close(out_empty.figure)
    assert out_empty.data.empty
    assert out_empty.chart.data == []

    # Direct empty object-dtype DataFrame to _create_figure and _create_chart
    empty_obj = pd.DataFrame(columns=["price", "yes_win_rate", "no_win_rate", "implied_prob"])
    fig_empty = MakerWinRateByDirectionAnalysis()._create_figure(empty_obj)
    plt.close(fig_empty)
    assert MakerWinRateByDirectionAnalysis()._create_chart(empty_obj).data == []

    # Single-quote paths with single-sided maker positions (only maker NO)
    base = tmp_path / "carol's maker dir"
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    _write_parquet(
        trades_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 40, "no_price": 60, "taker_side": "yes", "count": 5}]),
    )
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    out_quoted = MakerWinRateByDirectionAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        assert list(out_quoted.data["price"]) == [60]
        assert pd.isna(out_quoted.data.iloc[0]["yes_win_rate"])
        json.dumps(out_quoted.chart.data, allow_nan=False)
        assert out_quoted.chart.data == [
            {
                "price": 60,
                "Maker bought YES": None,
                "Maker bought NO": 0.0,
                "Implied probability": 60.0,
            }
        ]
    finally:
        plt.close(out_quoted.figure)
