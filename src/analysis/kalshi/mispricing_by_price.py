"""Analyze mispricing percentage by contract price for takers, makers, and combined."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, UnitType


class MispricingByPriceAnalysis(Analysis):
    """Analyze mispricing by contract price on Kalshi."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="mispricing_by_price",
            description="Mispricing analysis by contract price for takers, makers, and combined",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "price": pd.Series(dtype="int64"),
                "taker_trades": pd.Series(dtype="int64"),
                "taker_wins": pd.Series(dtype="float64"),
                "taker_win_rate": pd.Series(dtype="float64"),
                "maker_trades": pd.Series(dtype="int64"),
                "maker_wins": pd.Series(dtype="float64"),
                "maker_win_rate": pd.Series(dtype="float64"),
                "combined_trades": pd.Series(dtype="int64"),
                "combined_wins": pd.Series(dtype="float64"),
                "combined_win_rate": pd.Series(dtype="float64"),
                "implied_probability": pd.Series(dtype="float64"),
                "taker_mispricing_pct": pd.Series(dtype="float64"),
                "maker_mispricing_pct": pd.Series(dtype="float64"),
                "combined_mispricing_pct": pd.Series(dtype="float64"),
                "taker_mispricing_pp": pd.Series(dtype="float64"),
                "maker_mispricing_pp": pd.Series(dtype="float64"),
                "combined_mispricing_pp": pd.Series(dtype="float64"),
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
                # Query for taker, maker, and combined mispricing by price
                df = con.execute(
                    """
                    WITH raw_trades AS (
                        SELECT ticker, taker_side, yes_price, no_price
                        FROM read_parquet(?)
                    ),
                    resolved_markets AS (
                        SELECT ticker, result
                        FROM read_parquet(?)
                        WHERE status = 'finalized'
                          AND result IN ('yes', 'no')
                    ),
                    matched_trades AS (
                        SELECT
                            t.taker_side,
                            t.yes_price,
                            t.no_price,
                            m.result
                        FROM raw_trades t
                        INNER JOIN resolved_markets m ON t.ticker = m.ticker
                    ),
                    taker_positions AS (
                        SELECT
                            CASE WHEN taker_side = 'yes' THEN yes_price ELSE no_price END AS price,
                            CASE WHEN taker_side = result THEN 1 ELSE 0 END AS won
                        FROM matched_trades
                    ),
                    maker_positions AS (
                        SELECT
                            CASE WHEN taker_side = 'yes' THEN no_price ELSE yes_price END AS price,
                            CASE WHEN taker_side != result THEN 1 ELSE 0 END AS won
                        FROM matched_trades
                    ),
                    taker_stats AS (
                        SELECT
                            price,
                            COUNT(*) AS total_trades,
                            SUM(won) AS wins,
                            100.0 * SUM(won) / COUNT(*) AS win_rate
                        FROM taker_positions
                        GROUP BY price
                    ),
                    maker_stats AS (
                        SELECT
                            price,
                            COUNT(*) AS total_trades,
                            SUM(won) AS wins,
                            100.0 * SUM(won) / COUNT(*) AS win_rate
                        FROM maker_positions
                        GROUP BY price
                    ),
                    combined_positions AS (
                        SELECT * FROM taker_positions
                        UNION ALL
                        SELECT * FROM maker_positions
                    ),
                    combined_stats AS (
                        SELECT
                            price,
                            COUNT(*) AS total_trades,
                            SUM(won) AS wins,
                            100.0 * SUM(won) / COUNT(*) AS win_rate
                        FROM combined_positions
                        GROUP BY price
                    )
                    SELECT
                        COALESCE(t.price, m.price, c.price) AS price,
                        COALESCE(t.total_trades, 0) AS taker_trades,
                        COALESCE(t.wins, 0) AS taker_wins,
                        t.win_rate AS taker_win_rate,
                        COALESCE(m.total_trades, 0) AS maker_trades,
                        COALESCE(m.wins, 0) AS maker_wins,
                        m.win_rate AS maker_win_rate,
                        c.total_trades AS combined_trades,
                        c.wins AS combined_wins,
                        c.win_rate AS combined_win_rate
                    FROM taker_stats t
                    FULL OUTER JOIN maker_stats m ON t.price = m.price
                    FULL OUTER JOIN combined_stats c ON COALESCE(t.price, m.price) = c.price
                    WHERE COALESCE(t.price, m.price, c.price) BETWEEN 1 AND 99
                    ORDER BY price
                    """,
                    [[str(p) for p in trade_files], [str(p) for p in market_files]],
                ).df()

        if df.empty:
            df = self._empty_dataframe()

        # Calculate mispricing: (actual_win_rate - implied_probability) / implied_probability * 100
        # Price is in cents (1-99), so implied probability = price
        df["implied_probability"] = df["price"].astype(float)
        df["taker_mispricing_pct"] = (
            (df["taker_win_rate"] - df["implied_probability"]) / df["implied_probability"] * 100
        )
        df["maker_mispricing_pct"] = (
            (df["maker_win_rate"] - df["implied_probability"]) / df["implied_probability"] * 100
        )
        df["combined_mispricing_pct"] = (
            (df["combined_win_rate"] - df["implied_probability"]) / df["implied_probability"] * 100
        )

        # Calculate mispricing in percentage points (pp) for chart
        df["taker_mispricing_pp"] = df["taker_win_rate"] - df["implied_probability"]
        df["maker_mispricing_pp"] = df["maker_win_rate"] - df["implied_probability"]
        df["combined_mispricing_pp"] = df["combined_win_rate"] - df["implied_probability"]

        fig = self._create_figure(df)
        chart = self._create_chart(df)

        return AnalysisOutput(figure=fig, data=df, chart=chart)

    def _create_figure(self, df: pd.DataFrame) -> plt.Figure:
        """Create the matplotlib figure."""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(
            df["price"],
            df["taker_mispricing_pct"],
            s=30,
            alpha=0.7,
            color="#e74c3c",
            edgecolors="none",
            label="Taker",
        )
        ax.scatter(
            df["price"],
            df["maker_mispricing_pct"],
            s=30,
            alpha=0.7,
            color="#2ecc71",
            edgecolors="none",
            label="Maker",
        )
        ax.scatter(
            df["price"],
            df["combined_mispricing_pct"],
            s=30,
            alpha=0.7,
            color="#4C72B0",
            edgecolors="none",
            label="Combined",
        )

        ax.axhline(y=0, linestyle="--", color="gray", linewidth=1.5, label="Perfect calibration")
        ax.set_xlabel("Contract Price (cents)")
        ax.set_ylabel("Mispricing (%)")
        ax.set_title("Mispricing by Contract Price")
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 10))
        ax.set_xticks(range(0, 101, 1), minor=True)
        ax.legend(loc="lower right")

        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "price": int(row["price"]),
                "Taker": round(float(row["taker_mispricing_pp"]), 2) if pd.notna(row["taker_mispricing_pp"]) else None,
                "Maker": round(float(row["maker_mispricing_pp"]), 2) if pd.notna(row["maker_mispricing_pp"]) else None,
                "Combined": (
                    round(float(row["combined_mispricing_pp"]), 2) if pd.notna(row["combined_mispricing_pp"]) else None
                ),
            }
            for _, row in df.iterrows()
        ]

        return ChartConfig(
            type=ChartType.LINE,
            data=chart_data,
            xKey="price",
            yKeys=["Taker", "Maker", "Combined"],
            title="Mispricing by Contract Price",
            yUnit=UnitType.PERCENT,
            xLabel="Contract Price (cents)",
            yLabel="Mispricing (pp)",
            colors={"Taker": "#ef4444", "Maker": "#10b981", "Combined": "#6366f1"},
        )
