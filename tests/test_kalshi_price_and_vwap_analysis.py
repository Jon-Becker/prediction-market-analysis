"""Regression tests for Kalshi mispricing_by_price, yes_vs_no_by_price, and vwap_by_hour analyses."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis.kalshi.mispricing_by_price import MispricingByPriceAnalysis
from src.analysis.kalshi.vwap_by_hour import VwapByHourAnalysis
from src.analysis.kalshi.yes_vs_no_by_price import YesVsNoByPriceAnalysis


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
    if rows is None:
        rows = [{"ticker": "MKT-1", "status": "finalized", "result": "yes", "volume": 1000, "event_ticker": "EVT-1"}]
    return pd.DataFrame(rows)


def test_mispricing_preserves_single_sided_price_levels(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"

    # Taker buys YES at 3c (2 winning trades) -> maker buys NO at 97c (2 losing trades).
    # Neither taker@97 nor maker@3 has any trades, so price=3 and price=97 are each single-sided.
    trades = _make_trades(
        [
            {"trade_id": "t1", "yes_price": 3, "no_price": 97, "taker_side": "yes", "count": 10},
            {"trade_id": "t2", "yes_price": 3, "no_price": 97, "taker_side": "yes", "count": 5},
            {"trade_id": "t3", "yes_price": 50, "no_price": 50, "taker_side": "yes", "count": 4},
        ]
    )
    markets = _make_markets([{"ticker": "MKT-1", "status": "finalized", "result": "no", "volume": 1000}])
    _write_parquet(trades_dir / "trades.parquet", trades)
    _write_parquet(markets_dir / "markets.parquet", markets)

    output = MispricingByPriceAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        df = output.data
        assert list(df["price"]) == [3, 50, 97]

        row_3 = df[df["price"] == 3].iloc[0]
        assert row_3["taker_trades"] == 2
        assert row_3["taker_wins"] == 0
        assert row_3["taker_win_rate"] == pytest.approx(0.0)
        assert row_3["maker_trades"] == 0
        assert pd.isna(row_3["maker_win_rate"])
        assert row_3["combined_trades"] == 2
        assert row_3["combined_win_rate"] == pytest.approx(0.0)
        assert row_3["combined_mispricing_pct"] == pytest.approx(-100.0)

        row_97 = df[df["price"] == 97].iloc[0]
        assert row_97["taker_trades"] == 0
        assert pd.isna(row_97["taker_win_rate"])
        assert row_97["maker_trades"] == 2
        assert row_97["maker_wins"] == 2
        assert row_97["maker_win_rate"] == pytest.approx(100.0)
        assert row_97["combined_trades"] == 2
        assert row_97["combined_win_rate"] == pytest.approx(100.0)
        assert row_97["maker_mispricing_pct"] == pytest.approx((100.0 - 97.0) / 97.0 * 100.0)
        assert row_97["combined_mispricing_pct"] == pytest.approx((100.0 - 97.0) / 97.0 * 100.0)

        # Strict JSON disallows NaN; missing side must be serialized as None
        json.dumps(output.chart.data, allow_nan=False)
        chart_by_price = {entry["price"]: entry for entry in output.chart.data}
        assert chart_by_price[3]["Maker"] is None
        assert chart_by_price[3]["Taker"] == pytest.approx(-3.0)
        assert chart_by_price[97]["Taker"] is None
        assert chart_by_price[97]["Maker"] == pytest.approx(3.0)
    finally:
        plt.close(output.figure)


def test_mispricing_empty_missing_and_single_quote_paths(tmp_path: Path):
    # Missing dirs
    out_missing = MispricingByPriceAnalysis(
        trades_dir=tmp_path / "no_trades",
        markets_dir=tmp_path / "no_markets",
    ).run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []

    # Single-quote paths with valid data
    base = tmp_path / "bob's mispricing"
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    _write_parquet(
        trades_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 20, "no_price": 80, "taker_side": "yes"}]),
    )
    _write_parquet(markets_dir / "markets.parquet", _make_markets())
    out_quoted = MispricingByPriceAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    plt.close(out_quoted.figure)
    assert list(out_quoted.data["price"]) == [20, 80]


def test_yes_vs_no_excludes_zero_contract_prices_and_avoids_nan(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    trades = _make_trades(
        [
            {"trade_id": "t1", "yes_price": 3, "no_price": 97, "taker_side": "yes", "count": 10},
            {"trade_id": "t2", "yes_price": 50, "no_price": 50, "taker_side": "yes", "count": 0},
        ]
    )
    _write_parquet(trades_dir / "trades.parquet", trades)

    output = YesVsNoByPriceAnalysis(trades_dir=trades_dir).run()
    try:
        df = output.data
        assert list(df["price"]) == [3, 97]
        assert (df["total"] > 0).all()
        assert not df[["taker_yes_pct", "taker_no_pct", "maker_yes_pct", "maker_no_pct"]].isna().any().any()

        json.dumps(output.chart.data, allow_nan=False)
        chart_by_price = {entry["price"]: entry for entry in output.chart.data}
        assert set(chart_by_price.keys()) == {3, 97}
        assert chart_by_price[3]["taker_yes"] == pytest.approx(100.0)
        assert chart_by_price[97]["maker_no"] == pytest.approx(100.0)
    finally:
        plt.close(output.figure)


def test_yes_vs_no_empty_missing_and_single_quote_paths(tmp_path: Path):
    out_missing = YesVsNoByPriceAnalysis(trades_dir=tmp_path / "missing_trades").run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []

    # Only zero-contract trades -> empty output, no NaN
    zero_dir = tmp_path / "zero_trades"
    _write_parquet(
        zero_dir / "trades.parquet",
        _make_trades([{"trade_id": "t0", "yes_price": 50, "no_price": 50, "taker_side": "yes", "count": 0}]),
    )
    out_zero = YesVsNoByPriceAnalysis(trades_dir=zero_dir).run()
    plt.close(out_zero.figure)
    assert out_zero.data.empty
    assert out_zero.chart.data == []

    # Single-quote path
    quoted_dir = tmp_path / "alice's yes_no"
    _write_parquet(
        quoted_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 30, "no_price": 70, "taker_side": "no", "count": 20}]),
    )
    out_quoted = YesVsNoByPriceAnalysis(trades_dir=quoted_dir).run()
    plt.close(out_quoted.figure)
    assert list(out_quoted.data["price"]) == [30, 70]


def test_vwap_excludes_zero_contract_hours_and_avoids_nan(tmp_path: Path):
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    trades = _make_trades(
        [
            {
                "trade_id": "t1",
                "yes_price": 30,
                "no_price": 70,
                "taker_side": "yes",
                "count": 10,
                "created_time": pd.Timestamp("2025-01-01 12:05:00"),
            },
            {
                "trade_id": "t2",
                "yes_price": 50,
                "no_price": 50,
                "taker_side": "yes",
                "count": 30,
                "created_time": pd.Timestamp("2025-01-01 12:15:00"),
            },
            {
                "trade_id": "t3",
                "yes_price": 80,
                "no_price": 20,
                "taker_side": "yes",
                "count": 0,
                "created_time": pd.Timestamp("2025-01-01 13:05:00"),
            },
        ]
    )
    _write_parquet(trades_dir / "trades.parquet", trades)
    _write_parquet(markets_dir / "markets.parquet", _make_markets())

    output = VwapByHourAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    try:
        df = output.data
        assert list(df["hour_et"]) == [12]
        assert df.iloc[0]["vwap"] == pytest.approx(45.0)
        assert df.iloc[0]["total_contracts"] == 40
        json.dumps(output.chart.data, allow_nan=False)
        assert output.chart.data == [{"hour": 12, "VWAP": 45.0}]
    finally:
        plt.close(output.figure)


def test_vwap_empty_missing_and_single_quote_paths(tmp_path: Path):
    out_missing = VwapByHourAnalysis(
        trades_dir=tmp_path / "missing_trades",
        markets_dir=tmp_path / "missing_markets",
    ).run()
    plt.close(out_missing.figure)
    assert out_missing.data.empty
    assert out_missing.chart.data == []

    # Direct empty DataFrame (object dtype) should not crash _create_figure
    empty_fig = VwapByHourAnalysis()._create_figure(
        pd.DataFrame(columns=["hour_et", "vwap", "ci_lower", "ci_upper", "total_volume_usd"])
    )
    plt.close(empty_fig)

    # Empty trades parquet (0 rows with schema)
    empty_trades = tmp_path / "empty_trades"
    empty_markets = tmp_path / "empty_markets"
    _write_parquet(empty_trades / "trades.parquet", _make_trades([]))
    _write_parquet(empty_markets / "markets.parquet", _make_markets())
    out_empty = VwapByHourAnalysis(trades_dir=empty_trades, markets_dir=empty_markets).run()
    plt.close(out_empty.figure)
    assert out_empty.data.empty
    assert out_empty.chart.data == []

    # Single-quote paths
    base = tmp_path / "carol's vwap"
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    _write_parquet(
        trades_dir / "trades.parquet",
        _make_trades([{"trade_id": "t1", "yes_price": 40, "no_price": 60, "taker_side": "yes", "count": 5}]),
    )
    _write_parquet(markets_dir / "markets.parquet", _make_markets())
    out_quoted = VwapByHourAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
    plt.close(out_quoted.figure)
    assert list(out_quoted.data["hour_et"]) == [12]
    assert out_quoted.data.iloc[0]["vwap"] == pytest.approx(40.0)
