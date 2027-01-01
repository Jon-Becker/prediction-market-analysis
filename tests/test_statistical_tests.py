"""Regression tests for StatisticalTestsAnalysis."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analysis.kalshi.statistical_tests import StatisticalTestsAnalysis


def _write_parquet_pair(
    tmp_path: Path,
    trades_rows: list[dict],
    markets_rows: list[dict],
) -> tuple[Path, Path]:
    trades_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    trades_dir.mkdir()
    markets_dir.mkdir()
    pd.DataFrame(trades_rows).to_parquet(trades_dir / "trades_0_10000.parquet")
    pd.DataFrame(markets_rows).to_parquet(markets_dir / "markets_0_10000.parquet")
    return trades_dir, markets_dir


def test_trade_size_rank_biserial_sign_positive_when_makers_larger(tmp_path: Path):
    """Rank-biserial r must be +1.0 when maker sizes strictly exceed taker sizes."""
    # Taker buys YES at 10c (taker_size=$1.00, maker_size=$9.00 -> maker_mean / taker_mean = 9.0).
    trades = [
        {
            "trade_id": str(i),
            "ticker": "INXD-24JAN01",
            "count": 10,
            "yes_price": 10,
            "no_price": 90,
            "taker_side": "yes",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(120)
    ]
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    con = duckdb.connect()
    try:
        df = analysis._test_trade_size_by_role(con)
    finally:
        con.close()

    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row["maker_larger"]) is True
    assert row["ratio"] == pytest.approx(9.0)
    assert row["effect_size_r"] == pytest.approx(1.0)


def test_trade_size_rank_biserial_sign_negative_when_makers_smaller(tmp_path: Path):
    """Rank-biserial r must be -1.0 when maker sizes are strictly smaller than taker sizes."""
    trades = [
        {
            "trade_id": str(i),
            "ticker": "INXD-24JAN01",
            "count": 10,
            "yes_price": 90,
            "no_price": 10,
            "taker_side": "yes",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(120)
    ]
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    con = duckdb.connect()
    try:
        df = analysis._test_trade_size_by_role(con)
    finally:
        con.close()

    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row["maker_larger"]) is False
    assert row["effect_size_r"] == pytest.approx(-1.0)


def test_trade_size_performance_wls_r_squared_matches_sample_size_weights(tmp_path: Path):
    """WLS R^2 must use the same n_i (= weights**2) weights minimized by np.polyfit(..., w=sqrt(n))."""
    # Construct distinct trade_size bins with realistic heavy-tailed sample counts.
    # For a fixed binary outcome (won=0), excess = -price/100 and log10(size) = log10(count * price / 100).
    # Use clusters of small cheap losing trades, medium losing trades, and rare high-price winning trades
    # so that w=sqrt(n) and w^2=n produce materially different R^2 values.
    trades = []
    tid = 0
    # 20 size bins with exponentially decaying counts and varying win rates
    specs = [
        # (count, price_cents, n_trades, n_wins)
        (1, 1, 500, 0),  # size=0.01, log10=-2.0, excess=-0.01
        (2, 1, 250, 0),  # size=0.02, log10=-1.70, excess=-0.01
        (5, 2, 120, 0),  # size=0.10, log10=-1.0, excess=-0.02
        (20, 5, 60, 0),  # size=1.00, log10=0.0, excess=-0.05
        (50, 10, 30, 3),  # size=5.00, log10=0.70
        (200, 20, 15, 0),  # size=40.0, log10=1.60, excess=-0.20
        (500, 25, 10, 0),  # size=125.0, log10=2.10, excess=-0.25
        (1000, 50, 10, 9),  # size=500.0, log10=2.70, excess=+0.40
    ]
    for count, price, n_trades, _n_wins in specs:
        for _ in range(n_trades):
            tid += 1
            trades.append(
                {
                    "trade_id": str(tid),
                    "ticker": "INXD-24JAN01",
                    "count": count,
                    "yes_price": price,
                    "no_price": 100 - price,
                    "taker_side": "yes",
                    "created_time": "2024-06-01 12:00:00",
                }
            )
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    con = duckdb.connect()
    try:
        res = analysis._test_trade_size_performance(con)
    finally:
        con.close()

    # Independently compute exact WLS R^2 with weights w^2 = n on the same 20-bin pd.cut partition
    trade_df = pd.DataFrame(trades).merge(pd.DataFrame(markets), on="ticker")
    trade_df["trade_size"] = trade_df["count"] * trade_df["yes_price"] / 100.0
    trade_df["excess"] = (trade_df["result"] == "yes").astype(float) - trade_df["yes_price"] / 100.0
    trade_df["log_size"] = np.log10(trade_df["trade_size"].clip(lower=0.01))
    trade_df["size_bin"] = pd.cut(trade_df["log_size"], bins=20)
    bdf = (
        trade_df.groupby("size_bin", observed=True)
        .agg(mean_excess=("excess", "mean"), mean_log_size=("log_size", "mean"), n=("excess", "count"))
        .reset_index()
    )
    w = np.sqrt(bdf["n"].to_numpy(dtype=float))
    w2 = w**2
    slope, intercept = np.polyfit(bdf["mean_log_size"], bdf["mean_excess"], 1, w=w)
    pred = slope * bdf["mean_log_size"] + intercept
    ss_res = np.sum(w2 * (bdf["mean_excess"] - pred) ** 2)
    ss_tot = np.sum(w2 * (bdf["mean_excess"] - np.average(bdf["mean_excess"], weights=w2)) ** 2)
    expected_r2 = 1.0 - ss_res / ss_tot

    assert res["r_squared"] == pytest.approx(expected_r2, abs=1e-6)
    assert 0.0 <= res["r_squared"] <= 1.0


def test_category_gaps_handles_empty_finance_group_without_crashing(tmp_path: Path):
    """When Sports meets sample thresholds but no Finance markets exist, _test_category_gaps() must not crash."""
    trades = [
        {
            "trade_id": f"y-{i}",
            "ticker": "NFLGAME-25FEB01",
            "count": 10,
            "yes_price": 50,
            "no_price": 50,
            "taker_side": "yes",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(110)
    ] + [
        {
            "trade_id": f"n-{i}",
            "ticker": "NFLGAME-25FEB01",
            "count": 10,
            "yes_price": 50,
            "no_price": 50,
            "taker_side": "no",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(110)
    ]
    markets = [
        {
            "ticker": "NFLGAME-25FEB01",
            "event_ticker": "NFLGAME-25FEB01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    output = analysis.run()
    assert output.data is not None
    cat_row = output.data[output.data["test"] == "category_comparisons"].set_index("metric")["value"]
    assert int(cat_row["total_comparisons"]) == 0
    assert int(cat_row["all_significant_vs_finance"]) == 0
    # Confirm tests 1, 2, 5 still produced non-empty results while test 3 safely returned empty
    by_test = output.data.set_index(["test", "metric"])["value"]
    assert int(by_test[("trade_size_consistency", "bins_total")]) == 1
    assert int(by_test[("yes_no_asymmetry", "prices_total")]) == 1
    assert int(by_test[("maker_direction", "ranges_total")]) == 1


def test_trade_size_performance_constant_excess_returns_zero_r_squared(tmp_path: Path):
    """When multiple trade-size bins have identical excess return (ss_tot == 0), R^2 must be 0.0."""
    trades = [
        {
            "trade_id": str(i),
            "ticker": "INXD-24JAN01",
            "count": 1 if i < 10 else 10000,
            "yes_price": 50,
            "no_price": 50,
            "taker_side": "yes",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(20)
    ]
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    con = duckdb.connect()
    try:
        res = analysis._test_trade_size_performance(con)
    finally:
        con.close()

    assert res["r_squared"] == 0.0


def test_run_handles_below_threshold_dataset_without_keyerror(tmp_path: Path):
    """Small datasets below the 100-trade minimum sample threshold must return empty stats, not KeyError."""
    trades = [
        {
            "trade_id": str(i),
            "ticker": "INXD-24JAN01",
            "count": 5,
            "yes_price": 50,
            "no_price": 50,
            "taker_side": "yes",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(10)
    ]
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    output = analysis.run()
    assert output.data is not None
    by_test = output.data.set_index(["test", "metric"])["value"]
    assert int(by_test[("trade_size_consistency", "bins_total")]) == 0
    assert int(by_test[("yes_no_asymmetry", "prices_total")]) == 0
    assert int(by_test[("category_comparisons", "total_comparisons")]) == 0
    assert int(by_test[("maker_direction", "ranges_total")]) == 0


def test_zero_contract_trades_do_not_crash(tmp_path: Path):
    """Zero-contract trades must not trigger division-by-zero in asymmetry or maker direction tests."""
    trades = [
        {
            "trade_id": str(i),
            "ticker": "INXD-24JAN01",
            "count": 0,
            "yes_price": 50,
            "no_price": 50,
            "taker_side": "yes" if i % 2 == 0 else "no",
            "created_time": "2024-06-01 12:00:00",
        }
        for i in range(250)
    ]
    markets = [
        {
            "ticker": "INXD-24JAN01",
            "event_ticker": "INXD-24JAN01",
            "status": "finalized",
            "result": "yes",
        }
    ]
    trades_dir, markets_dir = _write_parquet_pair(tmp_path, trades, markets)
    analysis = StatisticalTestsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)

    output = analysis.run()
    assert output.data is not None
    by_test = output.data.set_index(["test", "metric"])["value"]
    assert int(by_test[("yes_no_asymmetry", "prices_total")]) == 0
    assert int(by_test[("maker_direction", "ranges_total")]) == 0
