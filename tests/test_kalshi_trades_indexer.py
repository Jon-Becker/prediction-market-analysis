"""Unit tests for KalshiTradesIndexer path handling, deduplication, and empty inputs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

import src.indexers.kalshi.trades as trades_mod
from src.indexers.kalshi.models import Trade
from src.indexers.kalshi.trades import KalshiTradesIndexer


class _FakeKalshiClient:
    """Offline stub for KalshiClient tracking requested tickers."""

    def __init__(
        self,
        trades_by_ticker: dict[str, list[Trade]] | None = None,
        fail_tickers: set[str] | None = None,
    ):
        self._trades_by_ticker = trades_by_ticker or {}
        self._fail_tickers = fail_tickers or set()
        self.requested_tickers: list[str] = []
        self.call_kwargs: list[dict] = []
        self.closed = False

    def get_market_trades(
        self,
        ticker: str,
        verbose: bool = True,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> list[Trade]:
        self.requested_tickers.append(ticker)
        self.call_kwargs.append({"ticker": ticker, "verbose": verbose, "min_ts": min_ts, "max_ts": max_ts})
        if ticker in self._fail_tickers:
            raise RuntimeError(f"simulated API error for {ticker}")
        return list(self._trades_by_ticker.get(ticker, []))

    def close(self) -> None:
        self.closed = True


def _make_trade(trade_id: str, ticker: str, count: int = 5) -> Trade:
    return Trade(
        trade_id=trade_id,
        ticker=ticker,
        count=count,
        yes_price=60,
        no_price=40,
        taker_side="yes",
        created_time=datetime(2025, 1, 1, 12, 0, 0),
    )


def _patch_dirs(monkeypatch: pytest.MonkeyPatch, data_dir: Path, markets_dir: Path, marker_file: Path) -> None:
    monkeypatch.setattr(trades_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(trades_mod, "MARKETS_DIR", markets_dir)
    monkeypatch.setattr(trades_mod, "CURSOR_FILE", marker_file)


def test_returns_gracefully_when_markets_dir_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_dirs(
        monkeypatch,
        data_dir=tmp_path / "trades",
        markets_dir=tmp_path / "missing_markets",
        marker_file=tmp_path / ".backfill_marker",
    )

    created_clients: list[_FakeKalshiClient] = []

    def _factory():
        c = _FakeKalshiClient()
        created_clients.append(c)
        return c

    with patch("src.indexers.kalshi.trades.KalshiClient", side_effect=_factory):
        KalshiTradesIndexer(max_workers=1).run()

    assert created_clients == []


def test_returns_gracefully_when_markets_dir_has_no_matching_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    markets_dir = tmp_path / "markets"
    markets_dir.mkdir()
    # Unrelated parquet file that does not match markets_*_*.parquet
    pd.DataFrame({"ticker": ["MKT-IGNORED"], "volume": [500]}).to_parquet(markets_dir / "other.parquet")

    _patch_dirs(
        monkeypatch,
        data_dir=tmp_path / "trades",
        markets_dir=markets_dir,
        marker_file=tmp_path / ".backfill_marker",
    )

    with patch("src.indexers.kalshi.trades.KalshiClient", side_effect=AssertionError("should not create client")):
        KalshiTradesIndexer(max_workers=1).run()


def test_handles_single_quote_in_paths_and_deduplicates_existing_trades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    base = tmp_path / "alice's kalshi data"
    data_dir = base / "trades"
    markets_dir = base / "markets"
    data_dir.mkdir(parents=True)
    markets_dir.mkdir(parents=True)

    pd.DataFrame(
        {
            "ticker": ["MKT-DONE", "MKT-NEW", "MKT-LOW"],
            "volume": [500, 300, 50],
        }
    ).to_parquet(markets_dir / "markets_0_10.parquet")

    pd.DataFrame(
        {
            "trade_id": ["old-1"],
            "ticker": ["MKT-DONE"],
            "count": [2],
            "yes_price": [50],
            "no_price": [50],
            "taker_side": ["yes"],
            "created_time": [pd.Timestamp("2025-01-01 00:00:00")],
            "_fetched_at": [pd.Timestamp("2025-01-01 00:00:00")],
        }
    ).to_parquet(data_dir / "trades_0_10.parquet")

    _patch_dirs(monkeypatch, data_dir=data_dir, markets_dir=markets_dir, marker_file=base / ".backfill_marker")

    client = _FakeKalshiClient(trades_by_ticker={"MKT-NEW": [_make_trade("new-1", "MKT-NEW")]})
    with patch("src.indexers.kalshi.trades.KalshiClient", return_value=client):
        KalshiTradesIndexer(min_ts=100, max_ts=200, max_workers=1).run()

    assert client.requested_tickers == ["MKT-NEW"]
    assert client.call_kwargs == [{"ticker": "MKT-NEW", "verbose": False, "min_ts": 100, "max_ts": 200}]
    assert client.closed is True

    saved_chunk = data_dir / "trades_10000_20000.parquet"
    assert saved_chunk.exists()
    saved_df = pd.read_parquet(saved_chunk)
    assert list(saved_df["trade_id"]) == ["new-1"]
    assert list(saved_df["ticker"]) == ["MKT-NEW"]


def test_ignores_unrelated_parquet_files_and_skips_completed_markets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    data_dir.mkdir()
    markets_dir.mkdir()

    pd.DataFrame({"ticker": ["MKT-A"], "volume": [500]}).to_parquet(markets_dir / "markets_0_10.parquet")
    pd.DataFrame({"ticker": ["MKT-OTHER"], "volume": [9999]}).to_parquet(markets_dir / "snapshot.parquet")

    pd.DataFrame(
        {
            "trade_id": ["t-a"],
            "ticker": ["MKT-A"],
            "count": [1],
            "yes_price": [40],
            "no_price": [60],
            "taker_side": ["yes"],
            "created_time": [pd.Timestamp("2025-01-01 00:00:00")],
            "_fetched_at": [pd.Timestamp("2025-01-01 00:00:00")],
        }
    ).to_parquet(data_dir / "trades_0_10.parquet")

    _patch_dirs(monkeypatch, data_dir=data_dir, markets_dir=markets_dir, marker_file=tmp_path / ".backfill_marker")

    client = _FakeKalshiClient()
    with patch("src.indexers.kalshi.trades.KalshiClient", return_value=client):
        KalshiTradesIndexer(max_workers=1).run()

    assert client.requested_tickers == []
    assert sorted(p.name for p in data_dir.glob("*.parquet")) == ["trades_0_10.parquet"]


def test_deduplicates_duplicate_trade_ids_within_single_ticker_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    data_dir.mkdir()
    markets_dir.mkdir()

    pd.DataFrame({"ticker": ["MKT-DUP"], "volume": [250]}).to_parquet(markets_dir / "markets_0_10.parquet")
    _patch_dirs(monkeypatch, data_dir=data_dir, markets_dir=markets_dir, marker_file=tmp_path / ".backfill_marker")

    dup_trades = [
        _make_trade("dup-1", "MKT-DUP", count=3),
        _make_trade("dup-1", "MKT-DUP", count=3),
        _make_trade("dup-2", "MKT-DUP", count=7),
    ]
    client = _FakeKalshiClient(trades_by_ticker={"MKT-DUP": dup_trades})
    with patch("src.indexers.kalshi.trades.KalshiClient", return_value=client):
        KalshiTradesIndexer(max_workers=1).run()

    saved_chunk = data_dir / "trades_0_10000.parquet"
    assert saved_chunk.exists()
    saved_df = pd.read_parquet(saved_chunk)
    assert list(saved_df["trade_id"]) == ["dup-1", "dup-2"]


def test_filters_null_ticker_in_markets_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    data_dir.mkdir()
    markets_dir.mkdir()

    pd.DataFrame({"ticker": [None, "MKT-VALID"], "volume": [500, 500]}).to_parquet(markets_dir / "markets_0_10.parquet")
    _patch_dirs(monkeypatch, data_dir=data_dir, markets_dir=markets_dir, marker_file=tmp_path / ".backfill_marker")

    client = _FakeKalshiClient(trades_by_ticker={"MKT-VALID": [_make_trade("t-valid", "MKT-VALID")]})
    with patch("src.indexers.kalshi.trades.KalshiClient", return_value=client):
        KalshiTradesIndexer(max_workers=1).run()

    assert client.requested_tickers == ["MKT-VALID"]
    assert client.closed is True


def test_closes_client_when_fetch_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "trades"
    markets_dir = tmp_path / "markets"
    data_dir.mkdir()
    markets_dir.mkdir()

    pd.DataFrame({"ticker": ["MKT-ERR"], "volume": [500]}).to_parquet(markets_dir / "markets_0_10.parquet")
    _patch_dirs(monkeypatch, data_dir=data_dir, markets_dir=markets_dir, marker_file=tmp_path / ".backfill_marker")

    client = _FakeKalshiClient(fail_tickers={"MKT-ERR"})
    with patch("src.indexers.kalshi.trades.KalshiClient", return_value=client):
        KalshiTradesIndexer(max_workers=1).run()

    assert client.requested_tickers == ["MKT-ERR"]
    assert client.closed is True
    assert list(data_dir.glob("*.parquet")) == []
