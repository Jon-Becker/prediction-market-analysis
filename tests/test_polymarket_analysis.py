"""Offline regression tests for Polymarket analysis edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis.polymarket.polymarket_calibration_by_bucket import PolymarketCalibrationByBucketAnalysis
from src.analysis.polymarket.polymarket_trades_over_time import PolymarketTradesOverTimeAnalysis
from src.analysis.polymarket.polymarket_win_rate_by_price import PolymarketWinRateByPriceAnalysis


def _write_resolved_market(markets_dir: Path, fpmm_address: str | None = None) -> None:
    markets_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "id": "market_1",
                "clob_token_ids": json.dumps(["tok_yes", "tok_no"]),
                "outcome_prices": json.dumps([1.0, 0.0]),
                "market_maker_address": fpmm_address,
                "closed": True,
            }
        ]
    ).to_parquet(markets_dir / "markets.parquet")


class TestPolymarketCalibrationByBucketEdgeCases:
    def test_zero_matched_trades_includes_brier_score_and_renders(self, tmp_path: Path):
        markets_dir = tmp_path / "markets"
        trades_dir = tmp_path / "trades"
        missing_legacy = tmp_path / "no_legacy"
        _write_resolved_market(markets_dir)
        trades_dir.mkdir()
        pd.DataFrame(
            [
                {
                    "block_number": 100,
                    "maker_asset_id": "0",
                    "taker_asset_id": "unmatched_token",
                    "maker_amount": 500_000,
                    "taker_amount": 1_000_000,
                }
            ]
        ).to_parquet(trades_dir / "trades.parquet")

        output = PolymarketCalibrationByBucketAnalysis(
            trades_dir=trades_dir,
            legacy_trades_dir=missing_legacy,
            markets_dir=markets_dir,
        ).run()

        assert output.data is not None and output.data.empty
        assert output.metadata == {
            "ece": 0.0,
            "mce": 0.0,
            "brier_score": 0.0,
            "total_trades": 0,
            "num_buckets": 0,
        }
        assert output.figure is not None
        plt.close(output.figure)

    def test_empty_or_missing_directories_do_not_crash(self, tmp_path: Path):
        empty_markets = tmp_path / "empty_markets"
        empty_trades = tmp_path / "empty_trades"
        empty_markets.mkdir()
        empty_trades.mkdir()

        output = PolymarketCalibrationByBucketAnalysis(
            trades_dir=empty_trades,
            legacy_trades_dir=tmp_path / "missing_legacy",
            markets_dir=empty_markets,
        ).run()

        assert output.data is not None and output.data.empty
        assert output.metadata["brier_score"] == 0.0
        assert output.metadata["total_trades"] == 0
        assert output.figure is not None
        plt.close(output.figure)

    def test_existing_empty_legacy_trades_dir_with_fpmm_resolution(self, tmp_path: Path):
        markets_dir = tmp_path / "markets"
        trades_dir = tmp_path / "trades"
        legacy_dir = tmp_path / "legacy"
        _write_resolved_market(markets_dir, fpmm_address="0xfpmm1")
        trades_dir.mkdir()
        legacy_dir.mkdir()

        pd.DataFrame(
            [
                {
                    "block_number": 100,
                    "maker_asset_id": "0",
                    "taker_asset_id": "tok_yes",
                    "maker_amount": 500_000,
                    "taker_amount": 1_000_000,
                }
            ]
        ).to_parquet(trades_dir / "trades.parquet")

        output = PolymarketCalibrationByBucketAnalysis(
            trades_dir=trades_dir,
            legacy_trades_dir=legacy_dir,
            markets_dir=markets_dir,
            collateral_lookup_path=tmp_path / "missing_lookup.json",
        ).run()

        assert output.data is not None and len(output.data) == 1
        assert output.metadata is not None
        assert output.metadata["total_trades"] == 2
        assert output.metadata["ece"] == 0.0
        assert output.metadata["brier_score"] == 0.25
        assert output.figure is not None
        plt.close(output.figure)


class TestPolymarketWinRateByPriceEdgeCases:
    def test_empty_directories_return_zero_metrics(self, tmp_path: Path):
        output = PolymarketWinRateByPriceAnalysis(
            trades_dir=tmp_path / "empty_trades",
            legacy_trades_dir=tmp_path / "missing_legacy",
            markets_dir=tmp_path / "missing_markets",
        ).run()

        assert output.data is not None and output.data.empty
        assert output.metadata == {
            "brier_score": 0.0,
            "log_loss": 0.0,
            "ece": 0.0,
            "total_trades": 0,
        }
        assert output.figure is not None
        plt.close(output.figure)

    def test_existing_empty_legacy_trades_dir_does_not_crash(self, tmp_path: Path):
        markets_dir = tmp_path / "markets"
        trades_dir = tmp_path / "trades"
        legacy_dir = tmp_path / "legacy"
        _write_resolved_market(markets_dir, fpmm_address="0xfpmm1")
        trades_dir.mkdir()
        legacy_dir.mkdir()

        pd.DataFrame(
            [
                {
                    "block_number": 100,
                    "maker_asset_id": "0",
                    "taker_asset_id": "tok_yes",
                    "maker_amount": 700_000,
                    "taker_amount": 1_000_000,
                }
            ]
        ).to_parquet(trades_dir / "trades.parquet")

        output = PolymarketWinRateByPriceAnalysis(
            trades_dir=trades_dir,
            legacy_trades_dir=legacy_dir,
            markets_dir=markets_dir,
            collateral_lookup_path=tmp_path / "missing_lookup.json",
        ).run()

        assert output.data is not None and sorted(output.data["price"].tolist()) == [30, 70]
        assert output.metadata is not None and output.metadata["total_trades"] == 2
        assert output.figure is not None
        plt.close(output.figure)


class TestPolymarketTradesOverTimeEdgeCases:
    def test_ctf_only_with_existing_empty_legacy_dir(self, tmp_path: Path):
        trades_dir = tmp_path / "trades"
        legacy_dir = tmp_path / "legacy"
        blocks_dir = tmp_path / "blocks"
        trades_dir.mkdir()
        legacy_dir.mkdir()
        blocks_dir.mkdir()

        pd.DataFrame([{"block_number": 100}, {"block_number": 100}]).to_parquet(trades_dir / "trades.parquet")
        pd.DataFrame([{"block_number": 100, "timestamp": "2024-06-01T12:00:00Z"}]).to_parquet(
            blocks_dir / "blocks.parquet"
        )

        output = PolymarketTradesOverTimeAnalysis(
            trades_dir=trades_dir,
            legacy_trades_dir=legacy_dir,
            blocks_dir=blocks_dir,
        ).run()

        assert output.data is not None and len(output.data) == 1
        assert int(output.data.iloc[0]["trade_count"]) == 2
        assert output.figure is not None
        plt.close(output.figure)

    def test_legacy_only_with_missing_ctf_dir(self, tmp_path: Path):
        legacy_dir = tmp_path / "legacy"
        blocks_dir = tmp_path / "blocks"
        legacy_dir.mkdir()
        blocks_dir.mkdir()

        pd.DataFrame([{"block_number": 200}, {"block_number": 200}, {"block_number": 200}]).to_parquet(
            legacy_dir / "legacy.parquet"
        )
        pd.DataFrame([{"block_number": 200, "timestamp": "2024-06-01T12:05:00Z"}]).to_parquet(
            blocks_dir / "blocks.parquet"
        )

        output = PolymarketTradesOverTimeAnalysis(
            trades_dir=tmp_path / "missing_trades",
            legacy_trades_dir=legacy_dir,
            blocks_dir=blocks_dir,
        ).run()

        assert output.data is not None and len(output.data) == 1
        assert int(output.data.iloc[0]["trade_count"]) == 3
        assert output.figure is not None
        plt.close(output.figure)

    def test_empty_blocks_dir_returns_empty_output(self, tmp_path: Path):
        trades_dir = tmp_path / "trades"
        blocks_dir = tmp_path / "blocks"
        trades_dir.mkdir()
        blocks_dir.mkdir()
        pd.DataFrame([{"block_number": 100}]).to_parquet(trades_dir / "trades.parquet")

        output = PolymarketTradesOverTimeAnalysis(
            trades_dir=trades_dir,
            legacy_trades_dir=tmp_path / "missing_legacy",
            blocks_dir=blocks_dir,
        ).run()

        assert output.data is not None and output.data.empty
        assert output.chart is not None and output.chart.data == []
        assert output.figure is not None
        plt.close(output.figure)
