"""Analyze trade size distribution by role (maker vs taker).

Tests whether makers place larger trades than takers on average,
which would be consistent with sophisticated, well-capitalized participants.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, UnitType


class TradeSizeByRoleAnalysis(Analysis):
    """Analyze trade size distribution by role (maker vs taker) on Kalshi."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="trade_size_by_role",
            description="Trade size comparison between makers and takers",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "role": pd.Series(dtype="object"),
                "mean_trade_size": pd.Series(dtype="float64"),
                "median_trade_size": pd.Series(dtype="float64"),
                "std_trade_size": pd.Series(dtype="float64"),
                "p25_trade_size": pd.Series(dtype="float64"),
                "p75_trade_size": pd.Series(dtype="float64"),
                "p90_trade_size": pd.Series(dtype="float64"),
                "p95_trade_size": pd.Series(dtype="float64"),
                "mean_contracts": pd.Series(dtype="float64"),
                "median_contracts": pd.Series(dtype="float64"),
                "n_trades": pd.Series(dtype="int64"),
                "total_volume": pd.Series(dtype="float64"),
            }
        )

    def run(self) -> AnalysisOutput:
        """Execute the analysis and return outputs."""
        trade_files = sorted(self.trades_dir.glob("*.parquet")) if self.trades_dir.exists() else []
        market_files = sorted(self.markets_dir.glob("*.parquet")) if self.markets_dir.exists() else []

        if not trade_files or not market_files:
            df = self._empty_dataframe()
        else:
            # Get aggregate trade size stats for takers and makers in a single scan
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
                            t.count AS contracts,
                            CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS taker_price,
                            CASE WHEN t.taker_side = 'yes' THEN t.no_price ELSE t.yes_price END AS maker_price
                        FROM read_parquet(?) t
                        INNER JOIN resolved_markets m ON t.ticker = m.ticker
                    ),
                    role_trades AS (
                        SELECT 'taker' AS role, contracts * taker_price / 100.0 AS trade_size_usd, contracts
                        FROM joined_trades
                        UNION ALL
                        SELECT 'maker' AS role, contracts * maker_price / 100.0 AS trade_size_usd, contracts
                        FROM joined_trades
                    )
                    SELECT
                        role,
                        AVG(trade_size_usd) AS mean_trade_size,
                        MEDIAN(trade_size_usd) AS median_trade_size,
                        STDDEV_POP(trade_size_usd) AS std_trade_size,
                        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY trade_size_usd) AS p25_trade_size,
                        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY trade_size_usd) AS p75_trade_size,
                        PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY trade_size_usd) AS p90_trade_size,
                        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY trade_size_usd) AS p95_trade_size,
                        AVG(contracts) AS mean_contracts,
                        MEDIAN(contracts) AS median_contracts,
                        COUNT(*) AS n_trades,
                        SUM(trade_size_usd) AS total_volume
                    FROM role_trades
                    GROUP BY role
                    ORDER BY CASE WHEN role = 'taker' THEN 0 ELSE 1 END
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
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(2)
        width = 0.35

        roles = ["taker", "maker"]
        by_role = (
            df.drop_duplicates(subset=["role"], keep="last").set_index("role")
            if not df.empty and "role" in df.columns
            else pd.DataFrame()
        )
        mean_vals: list[float] = []
        median_vals: list[float] = []
        for role in roles:
            if not by_role.empty and role in by_role.index:
                mean_val = by_role.loc[role, "mean_trade_size"]
                median_val = by_role.loc[role, "median_trade_size"]
                mean_vals.append(float(mean_val) if pd.notna(mean_val) else np.nan)
                median_vals.append(float(median_val) if pd.notna(median_val) else np.nan)
            else:
                mean_vals.append(np.nan)
                median_vals.append(np.nan)

        ax.bar(
            x - width / 2,
            mean_vals,
            width,
            label="Mean",
            color="#3498db",
            alpha=0.8,
        )
        ax.bar(
            x + width / 2,
            median_vals,
            width,
            label="Median",
            color="#e74c3c",
            alpha=0.8,
        )
        ax.set_ylabel("Trade Size (USD)")
        ax.set_title("Trade Size by Role: Mean vs Median")
        ax.set_xticks(x)
        ax.set_xticklabels(["Taker", "Maker"])
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for i, (mean, median) in enumerate(zip(mean_vals, median_vals)):
            if np.isfinite(mean):
                ax.annotate(f"${mean:.0f}", (i - width / 2, mean), ha="center", va="bottom", fontsize=9)
            if np.isfinite(median):
                ax.annotate(f"${median:.0f}", (i + width / 2, median), ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "role": str(row["role"]).title(),
                "Mean": round(float(row["mean_trade_size"]), 2) if pd.notna(row["mean_trade_size"]) else None,
                "Median": round(float(row["median_trade_size"]), 2) if pd.notna(row["median_trade_size"]) else None,
            }
            for _, row in df.iterrows()
            if pd.notna(row.get("mean_trade_size")) or pd.notna(row.get("median_trade_size"))
        ]

        return ChartConfig(
            type=ChartType.BAR,
            data=chart_data,
            xKey="role",
            yKeys=["Mean", "Median"],
            title="Trade Size Statistics by Role",
            yUnit=UnitType.DOLLARS,
            xLabel="Role",
            yLabel="Trade Size (USD)",
        )
