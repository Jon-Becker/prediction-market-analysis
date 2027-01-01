"""Offline regression tests for Kalshi and cross-platform analysis edge cases."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.comparison.win_rate_by_price_animated import WinRateByPriceAnimatedAnalysis
from src.analysis.kalshi.ev_yes_vs_no import EvYesVsNoAnalysis
from src.analysis.kalshi.kalshi_calibration_deviation_over_time import KalshiCalibrationDeviationOverTimeAnalysis
from src.analysis.kalshi.longshot_volume_share_over_time import LongshotVolumeShareOverTimeAnalysis
from src.analysis.kalshi.maker_vs_taker_returns import MakerVsTakerReturnsAnalysis
from src.analysis.kalshi.market_types import MarketTypesAnalysis
from src.analysis.kalshi.meta_stats import MetaStatsAnalysis
from src.analysis.kalshi.volume_over_time import VolumeOverTimeAnalysis


def _write_empty_kalshi_tables(base: Path) -> tuple[Path, Path]:
    trades_dir = base / "trades"
    markets_dir = base / "markets"
    trades_dir.mkdir(parents=True, exist_ok=True)
    markets_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "trade_id": pd.Series(dtype="str"),
            "ticker": pd.Series(dtype="str"),
            "count": pd.Series(dtype="int64"),
            "yes_price": pd.Series(dtype="int64"),
            "no_price": pd.Series(dtype="int64"),
            "taker_side": pd.Series(dtype="str"),
            "created_time": pd.Series(dtype="datetime64[ns]"),
        }
    ).to_parquet(trades_dir / "trades.parquet")
    pd.DataFrame(
        {
            "ticker": pd.Series(dtype="str"),
            "status": pd.Series(dtype="str"),
            "result": pd.Series(dtype="str"),
            "volume": pd.Series(dtype="int64"),
            "event_ticker": pd.Series(dtype="str"),
        }
    ).to_parquet(markets_dir / "markets.parquet")
    return trades_dir, markets_dir


class TestMarketTypesEdgeCases:
    def test_zero_volume_groups_do_not_cause_zero_division(self, tmp_path: Path):
        markets_dir = tmp_path / "markets"
        markets_dir.mkdir()
        pd.DataFrame(
            [
                {"event_ticker": "INXD-24JAN01", "volume": 0},
                {"event_ticker": "NFLGAME-24FEB01", "volume": 5000},
            ]
        ).to_parquet(markets_dir / "markets.parquet")

        output = MarketTypesAnalysis(markets_dir=markets_dir).run()

        assert output.chart is not None
        group_names = [node["name"] for node in output.chart.data]
        assert group_names == ["Sports"]
        assert output.figure is not None
        plt.close(output.figure)

    def test_all_zero_volume_and_empty_markets_render_without_crash(self, tmp_path: Path):
        markets_dir = tmp_path / "markets"
        markets_dir.mkdir()
        pd.DataFrame([{"event_ticker": "INXD-24JAN01", "volume": 0}]).to_parquet(markets_dir / "markets.parquet")

        output = MarketTypesAnalysis(markets_dir=markets_dir).run()
        assert output.chart is not None and output.chart.data == []
        assert output.figure is not None
        plt.close(output.figure)

        empty_df = pd.DataFrame(columns=["category", "total_volume", "group"])
        fig = MarketTypesAnalysis(markets_dir=markets_dir)._create_figure(empty_df, empty_df)
        assert fig is not None
        plt.close(fig)


class TestWinRateByPriceAnimatedEdgeCases:
    def test_mismatched_final_trade_dates_preserve_both_platforms_in_output(self):
        analysis = WinRateByPriceAnimatedAnalysis()
        kalshi_agg = pd.DataFrame(
            [
                {"week": pd.Timestamp("2024-06-01"), "price": 50, "total": 1000, "wins": 500},
                {"week": pd.Timestamp("2024-06-03"), "price": 50, "total": 200, "wins": 120},
            ]
        )
        poly_agg = pd.DataFrame(
            [
                {"week": pd.Timestamp("2024-06-01"), "price": 50, "total": 1000, "wins": 400},
                {"week": pd.Timestamp("2024-06-02"), "price": 50, "total": 100, "wins": 60},
            ]
        )

        with (
            patch.object(analysis, "_load_kalshi_aggregates", return_value=kalshi_agg),
            patch.object(analysis, "_load_polymarket_aggregates", return_value=poly_agg),
        ):
            output = analysis.run()

        assert output.data is not None
        platforms = set(output.data["platform"].tolist())
        assert platforms == {"kalshi", "polymarket"}

        poly_row = output.data[output.data["platform"] == "polymarket"].iloc[0]
        assert poly_row["total"] == 1100
        assert poly_row["wins"] == 460
        assert np.isclose(poly_row["win_rate"], 100.0 * 460 / 1100)

    def test_empty_valid_weeks_animate_does_not_raise_index_error(self, tmp_path: Path):
        analysis = WinRateByPriceAnimatedAnalysis(
            kalshi_trades_dir=tmp_path / "missing_kt",
            kalshi_markets_dir=tmp_path / "missing_km",
            polymarket_trades_dir=tmp_path / "missing_pt",
            polymarket_legacy_trades_dir=tmp_path / "missing_pl",
            polymarket_markets_dir=tmp_path / "missing_pm",
            polymarket_blocks_dir=tmp_path / "missing_pb",
        )
        output = analysis.run()

        assert output.data is not None and output.data.empty
        assert output.metadata == {"total_weeks": 0}
        # Invoke frame 0 just like FuncAnimation.save() does
        lines = output.figure._func(0)
        assert len(lines) == 3


class TestKalshiAnalysesEmptyAndBoundaryCases:
    def test_ev_yes_vs_no_empty_trades_and_missing_prices(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        output = EvYesVsNoAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()

        assert output.data is not None and len(output.data) == 99
        assert output.data["best_ev"].isna().all()
        assert output.data["best_bet"].isna().all()
        assert output.figure is not None
        plt.close(output.figure)

    def test_ev_yes_vs_no_single_sided_price_selects_available_side(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        pd.DataFrame(
            [
                {
                    "trade_id": "1",
                    "ticker": "M1",
                    "count": 10,
                    "yes_price": 0,
                    "no_price": 50,
                    "taker_side": "no",
                    "created_time": pd.Timestamp("2024-06-01"),
                }
            ]
        ).to_parquet(trades_dir / "trades.parquet")
        pd.DataFrame(
            [{"ticker": "M1", "status": "finalized", "result": "no", "volume": 100, "event_ticker": "E1"}]
        ).to_parquet(markets_dir / "markets.parquet")

        output = EvYesVsNoAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
        row_50 = output.data[output.data["price"] == 50].iloc[0]
        row_10 = output.data[output.data["price"] == 10].iloc[0]
        assert row_50["best_bet"] == "NO"
        assert np.isclose(row_50["best_ev"], 50.0)
        assert pd.isna(row_10["best_ev"])
        assert pd.isna(row_10["best_bet"])
        plt.close(output.figure)

    def test_kalshi_calibration_deviation_empty_trades(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        output = KalshiCalibrationDeviationOverTimeAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()

        assert output.data is not None and output.data.empty
        assert list(output.data.columns) == ["date", "mean_absolute_deviation"]
        assert output.figure is not None
        plt.close(output.figure)

    def test_longshot_volume_share_no_longshots_and_empty(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        output_empty = LongshotVolumeShareOverTimeAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
        assert output_empty.data is not None and output_empty.data.empty
        plt.close(output_empty.figure)

        pd.DataFrame(
            [
                {
                    "trade_id": "1",
                    "ticker": "M1",
                    "count": 10,
                    "yes_price": 50,
                    "no_price": 50,
                    "taker_side": "yes",
                    "created_time": pd.Timestamp("2024-06-01"),
                }
            ]
        ).to_parquet(trades_dir / "trades.parquet")
        pd.DataFrame(
            [{"ticker": "M1", "status": "finalized", "result": "yes", "volume": 100, "event_ticker": "E1"}]
        ).to_parquet(markets_dir / "markets.parquet")

        output_no_longshots = LongshotVolumeShareOverTimeAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()
        assert output_no_longshots.data is not None and output_no_longshots.data.empty
        assert output_no_longshots.figure is not None
        plt.close(output_no_longshots.figure)

    def test_meta_stats_empty_trades(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        analysis = MetaStatsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir)
        output = analysis.run()

        assert output.data is not None
        vol_row = output.data[output.data["metric"] == "total_volume"].iloc[0]
        assert vol_row["value"] == 0
        assert vol_row["formatted"] == "0"
        macros = analysis.generate_latex_macros()
        assert r"\newcommand{\totalVolume}{0}" in macros

    def test_volume_over_time_empty_trades(self, tmp_path: Path):
        trades_dir, _ = _write_empty_kalshi_tables(tmp_path)
        output = VolumeOverTimeAnalysis(trades_dir=trades_dir).run()

        assert output.data is not None and output.data.empty
        assert output.figure is not None
        plt.close(output.figure)

    def test_maker_vs_taker_returns_zero_variance_yields_nan_not_inf(self, tmp_path: Path):
        trades_dir, markets_dir = _write_empty_kalshi_tables(tmp_path)
        pd.DataFrame(
            [
                {"trade_id": "1", "ticker": "M1", "count": 10, "yes_price": 10, "no_price": 90, "taker_side": "yes"},
                {"trade_id": "2", "ticker": "M1", "count": 20, "yes_price": 10, "no_price": 90, "taker_side": "no"},
            ]
        ).to_parquet(trades_dir / "trades.parquet")
        pd.DataFrame(
            [{"ticker": "M1", "status": "finalized", "result": "yes", "volume": 100, "event_ticker": "E1"}]
        ).to_parquet(markets_dir / "markets.parquet")

        output = MakerVsTakerReturnsAnalysis(trades_dir=trades_dir, markets_dir=markets_dir).run()

        assert output.data is not None and len(output.data) == 2
        assert not np.isinf(output.data["taker_z"]).any()
        assert not np.isinf(output.data["maker_z"]).any()
        assert output.data["taker_z"].isna().all()
        assert output.data["maker_z"].isna().all()
        assert output.figure is not None
        plt.close(output.figure)
