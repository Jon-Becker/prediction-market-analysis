"""Analyze excess returns by hour of day (ET).

Examines whether trading performance varies by time of day, potentially
revealing when informed vs. uninformed participants are most active.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, UnitType


class ReturnsByHourAnalysis(Analysis):
    """Analyze excess returns by hour of day on Kalshi."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="returns_by_hour",
            description="Excess returns by hour of day (ET)",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "hour_et": pd.Series(dtype="int64"),
                "win_rate": pd.Series(dtype="float64"),
                "avg_implied_prob": pd.Series(dtype="float64"),
                "excess_return": pd.Series(dtype="float64"),
                "var_excess": pd.Series(dtype="float64"),
                "total_contracts": pd.Series(dtype="float64"),
                "total_volume_usd": pd.Series(dtype="float64"),
                "n_trades": pd.Series(dtype="int64"),
                "se": pd.Series(dtype="float64"),
                "ci_lower": pd.Series(dtype="float64"),
                "ci_upper": pd.Series(dtype="float64"),
            }
        )

    def run(self) -> AnalysisOutput:
        """Execute the analysis and return outputs."""
        trade_files = sorted(self.trades_dir.glob("*.parquet")) if self.trades_dir.exists() else []
        market_files = sorted(self.markets_dir.glob("*.parquet")) if self.markets_dir.exists() else []

        if not trade_files or not market_files:
            df = self._empty_dataframe()
        else:
            # Compute excess returns by hour of day (ET)
            with duckdb.connect() as con:
                df = con.execute(
                    """
                    WITH resolved_markets AS (
                        SELECT ticker, result
                        FROM read_parquet(?)
                        WHERE status = 'finalized'
                          AND result IN ('yes', 'no')
                    ),
                    trade_data AS (
                        SELECT
                            EXTRACT(HOUR FROM TRY_CAST(t.created_time AS TIMESTAMP)) AS hour_et,
                            CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS price,
                            CASE WHEN t.taker_side = m.result THEN 1.0 ELSE 0.0 END AS won,
                            t.count AS contracts,
                            t.count * (CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END) / 100.0 AS volume_usd
                        FROM read_parquet(?) t
                        INNER JOIN resolved_markets m ON t.ticker = m.ticker
                    )
                    SELECT
                        hour_et,
                        AVG(won) AS win_rate,
                        AVG(price / 100.0) AS avg_implied_prob,
                        AVG(won - price / 100.0) AS excess_return,
                        VAR_SAMP(won - price / 100.0) AS var_excess,
                        SUM(contracts) AS total_contracts,
                        SUM(volume_usd) AS total_volume_usd,
                        COUNT(*) AS n_trades
                    FROM trade_data
                    WHERE hour_et IS NOT NULL
                    GROUP BY hour_et
                    ORDER BY hour_et
                    """,
                    [[str(p) for p in market_files], [str(p) for p in trade_files]],
                ).df()

            if df.empty:
                df = self._empty_dataframe()
            else:
                # Calculate standard error and 95% CI (preserves NaN when VAR_SAMP is NULL for n=1)
                df["se"] = np.sqrt(df["var_excess"].clip(lower=0.0) / df["n_trades"])
                df["ci_lower"] = df["excess_return"] - 1.96 * df["se"]
                df["ci_upper"] = df["excess_return"] + 1.96 * df["se"]

        fig = self._create_figure(df)
        chart = self._create_chart(df)

        return AnalysisOutput(figure=fig, data=df, chart=chart)

    def _create_figure(self, df: pd.DataFrame) -> plt.Figure:
        """Create the matplotlib figure."""
        fig, ax1 = plt.subplots(figsize=(12, 6))

        if not df.empty:
            hours = pd.to_numeric(df["hour_et"], errors="coerce").to_numpy(dtype=float)
            excess = pd.to_numeric(df["excess_return"], errors="coerce").to_numpy(dtype=float) * 100
            ax1.bar(hours, excess, color="#4C72B0", alpha=0.7, width=0.8)

        ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

        ax1.set_xlabel("Hour of Day (ET)")
        ax1.set_ylabel("Excess Return (pp)")
        ax1.set_title("Excess Return by Hour of Day")
        ax1.set_xlim(-0.5, 23.5)
        ax1.set_xticks(range(0, 24, 2))
        ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=45)
        ax1.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "hour": int(row["hour_et"]),
                "Excess Return": round(float(row["excess_return"]) * 100, 2)
                if pd.notna(row["excess_return"])
                else None,
            }
            for _, row in df.iterrows()
            if pd.notna(row.get("hour_et"))
        ]

        return ChartConfig(
            type=ChartType.BAR,
            data=chart_data,
            xKey="hour",
            yKeys=["Excess Return"],
            title="Excess Return by Hour of Day (ET)",
            yUnit=UnitType.PERCENT,
        )
