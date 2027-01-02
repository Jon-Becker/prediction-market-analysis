"""Analyze win rate by price to assess market calibration."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, UnitType


class WinRateByPriceAnalysis(Analysis):
    """Analyze win rate by price to assess market calibration on Kalshi."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="win_rate_by_price",
            description="Win rate vs price market calibration analysis",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "price": pd.Series(dtype="int64"),
                "total_trades": pd.Series(dtype="int64"),
                "wins": pd.Series(dtype="int64"),
                "win_rate": pd.Series(dtype="float64"),
            }
        )

    def run(self) -> AnalysisOutput:
        """Execute the analysis and return outputs."""
        trade_files = sorted(self.trades_dir.glob("*.parquet")) if self.trades_dir.exists() else []
        market_files = sorted(self.markets_dir.glob("*.parquet")) if self.markets_dir.exists() else []

        if not trade_files or not market_files:
            df = self._empty_dataframe()
        else:
            with duckdb.connect() as con:
                df = con.execute(
                    """
                    WITH resolved_markets AS (
                        SELECT ticker, result
                        FROM read_parquet(?)
                        WHERE status = 'finalized'
                          AND result IN ('yes', 'no')
                    ),
                    joined_trades AS (
                        SELECT
                            CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS taker_price,
                            CASE WHEN t.taker_side = 'yes' THEN t.no_price ELSE t.yes_price END AS maker_price,
                            CASE WHEN t.taker_side = m.result THEN 1 ELSE 0 END AS taker_won,
                            CASE WHEN t.taker_side != m.result THEN 1 ELSE 0 END AS maker_won
                        FROM read_parquet(?) t
                        INNER JOIN resolved_markets m ON t.ticker = m.ticker
                    ),
                    all_positions AS (
                        SELECT taker_price AS price, taker_won AS won
                        FROM joined_trades

                        UNION ALL

                        SELECT maker_price AS price, maker_won AS won
                        FROM joined_trades
                    )
                    SELECT
                        price,
                        COUNT(*) AS total_trades,
                        SUM(won) AS wins,
                        100.0 * SUM(won) / COUNT(*) AS win_rate
                    FROM all_positions
                    WHERE price IS NOT NULL
                    GROUP BY price
                    ORDER BY price
                    """,
                    [[str(p) for p in market_files], [str(p) for p in trade_files]],
                ).df()

            if df.empty:
                df = self._empty_dataframe()

        fig = self._create_figure(df)
        chart = self._create_chart(df)

        return AnalysisOutput(figure=fig, data=df, chart=chart)

    def _create_figure(self, df: pd.DataFrame) -> plt.Figure:
        """Create the matplotlib figure."""
        fig, ax = plt.subplots(figsize=(10, 10))
        if not df.empty:
            ax.scatter(
                pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(df["win_rate"], errors="coerce").to_numpy(dtype=float),
                s=30,
                alpha=0.8,
                color="#4C72B0",
                edgecolors="none",
            )
        ax.plot(
            [0, 100],
            [0, 100],
            linestyle="--",
            color="#D65F5F",
            linewidth=1.5,
            label="Perfect calibration",
        )
        ax.set_xlabel("Contract Price (cents)")
        ax.set_ylabel("Win Rate (%)")
        ax.set_title("Win Rate vs Price: Market Calibration")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 101, 10))
        ax.set_xticks(range(0, 101, 1), minor=True)
        ax.set_yticks(range(0, 101, 10))
        ax.set_yticks(range(0, 101, 1), minor=True)
        ax.set_aspect("equal")
        ax.legend(loc="upper left")
        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "price": int(row["price"]),
                "actual": round(float(row["win_rate"]), 2) if pd.notna(row["win_rate"]) else None,
                "implied": int(row["price"]),
            }
            for _, row in df.iterrows()
            if pd.notna(row.get("price")) and 1 <= row["price"] <= 99
        ]

        return ChartConfig(
            type=ChartType.LINE,
            data=chart_data,
            xKey="price",
            yKeys=["actual", "implied"],
            title="Actual Win Rate vs Contract Price",
            strokeDasharrays=[None, "5 5"],
            yUnit=UnitType.PERCENT,
            xLabel="Contract Price (cents)",
            yLabel="Actual Win Rate (%)",
        )
