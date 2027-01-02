"""Analyze win rate by trade size with confidence intervals.

Examines whether larger trades are more informed (higher excess win rate),
controlling for contract price. Computes 95% confidence intervals for
each trade size bucket.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, ScaleType, UnitType


class WinRateByTradeSizeAnalysis(Analysis):
    """Analyze win rate by trade size on Kalshi."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="win_rate_by_trade_size",
            description="Win rate by trade size with price adjustment",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "trade_size_bin": pd.Series(dtype="float64"),
                "win_rate": pd.Series(dtype="float64"),
                "expected_win_rate": pd.Series(dtype="float64"),
                "excess_win_rate": pd.Series(dtype="float64"),
                "var_excess": pd.Series(dtype="float64"),
                "n_trades": pd.Series(dtype="int64"),
                "total_volume": pd.Series(dtype="float64"),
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
            # Compute excess win rate by trade size bin with variance for CI
            # Uses log-scale bins and controls for price by computing excess win rate
            with duckdb.connect() as con:
                df = con.execute(
                    """
                    WITH trade_data AS (
                        SELECT
                            t.count * (CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END) / 100.0 AS trade_size_usd,
                            CASE WHEN t.taker_side = m.result THEN 1.0 ELSE 0.0 END AS won,
                            (CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END) / 100.0 AS expected_win_rate
                        FROM read_parquet(?) t
                        INNER JOIN read_parquet(?) m ON t.ticker = m.ticker
                        WHERE m.status = 'finalized'
                          AND m.result IN ('yes', 'no')
                    ),
                    binned AS (
                        SELECT
                            POWER(10, FLOOR(LOG10(GREATEST(trade_size_usd, 0.01)) * 4) / 4.0) AS bin_lower,
                            AVG(won) AS win_rate,
                            AVG(expected_win_rate) AS expected_win_rate,
                            AVG(won - expected_win_rate) AS excess_win_rate,
                            VAR_SAMP(won - expected_win_rate) AS var_excess,
                            COUNT(*) AS n_trades,
                            SUM(trade_size_usd) AS total_volume
                        FROM trade_data
                        GROUP BY bin_lower
                        HAVING COUNT(*) >= 10
                    )
                    SELECT
                        bin_lower AS trade_size_bin,
                        win_rate,
                        expected_win_rate,
                        excess_win_rate,
                        var_excess,
                        n_trades,
                        total_volume
                    FROM binned
                    ORDER BY bin_lower
                    """,
                    [[str(p) for p in trade_files], [str(p) for p in market_files]],
                ).df()

            if df.empty:
                df = self._empty_dataframe()
            else:
                # Calculate standard error and 95% CI
                df["se"] = np.sqrt(df["var_excess"].clip(lower=0.0) / df["n_trades"])
                df["ci_lower"] = df["excess_win_rate"] - 1.96 * df["se"]
                df["ci_upper"] = df["excess_win_rate"] + 1.96 * df["se"]

        fig = self._create_figure(df)
        chart = self._create_chart(df)

        return AnalysisOutput(figure=fig, data=df, chart=chart)

    def _create_figure(self, df: pd.DataFrame) -> plt.Figure:
        """Create the matplotlib figure."""
        fig, ax = plt.subplots(figsize=(10, 6))

        if not df.empty:
            x = pd.to_numeric(df["trade_size_bin"], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df["excess_win_rate"], errors="coerce").to_numpy(dtype=float) * 100
            ci_lower = pd.to_numeric(df["ci_lower"], errors="coerce").to_numpy(dtype=float) * 100
            ci_upper = pd.to_numeric(df["ci_upper"], errors="coerce").to_numpy(dtype=float) * 100

            has_positive_x = bool(np.any(np.isfinite(x) & (x > 0)))
            if has_positive_x:
                # Plot confidence band
                ax.fill_between(x, ci_lower, ci_upper, alpha=0.2, color="#4C72B0", label="95% CI")

                # Plot line
                ax.plot(
                    x,
                    y,
                    color="#4C72B0",
                    linewidth=2,
                    marker="o",
                    markersize=4,
                    label="Excess Win Rate",
                )
                ax.set_xscale("log")
                ax.legend(loc="lower right")
                ax.grid(True, alpha=0.3, which="both")
        else:
            ax.grid(True, alpha=0.3)

        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_xlabel("Trade Size (USD)")
        ax.set_ylabel("Excess Win Rate (pp)")
        ax.set_title("Win Rate by Trade Size (price-adjusted)")

        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "trade_size": round(float(row["trade_size_bin"]), 2) if pd.notna(row["trade_size_bin"]) else None,
                "Excess Win Rate": round(float(row["excess_win_rate"]) * 100, 2)
                if pd.notna(row["excess_win_rate"])
                else None,
                "95% CI Lower": round(float(row["ci_lower"]) * 100, 2) if pd.notna(row["ci_lower"]) else None,
                "95% CI Upper": round(float(row["ci_upper"]) * 100, 2) if pd.notna(row["ci_upper"]) else None,
            }
            for _, row in df.iterrows()
            if pd.notna(row.get("trade_size_bin"))
        ]

        return ChartConfig(
            type=ChartType.LINE,
            data=chart_data,
            xKey="trade_size",
            yKeys=["Excess Win Rate", "95% CI Lower", "95% CI Upper"],
            title="Excess Win Rate by Trade Size",
            xScale=ScaleType.LOG,
            yUnit=UnitType.PERCENT,
            colors={
                "Excess Win Rate": "#4C72B0",
                "95% CI Lower": "#4C72B0",
                "95% CI Upper": "#4C72B0",
            },
            strokeDasharrays=[None, "5 5", "5 5"],
        )
