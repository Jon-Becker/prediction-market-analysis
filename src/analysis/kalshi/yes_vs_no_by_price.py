"""Analyze YES/NO preference by price, comparing takers vs makers."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import ChartConfig, ChartType, UnitType


class YesVsNoByPriceAnalysis(Analysis):
    """Analyze YES/NO preference by price, comparing takers vs makers."""

    def __init__(
        self,
        trades_dir: Path | str | None = None,
    ):
        super().__init__(
            name="yes_vs_no_by_price",
            description="YES vs NO volume by price with taker/maker breakdown",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")

    @staticmethod
    def _empty_dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "price": pd.Series(dtype="int64"),
                "taker_yes": pd.Series(dtype="float64"),
                "taker_no": pd.Series(dtype="float64"),
                "maker_yes": pd.Series(dtype="float64"),
                "maker_no": pd.Series(dtype="float64"),
                "total": pd.Series(dtype="float64"),
                "taker_yes_pct": pd.Series(dtype="float64"),
                "taker_no_pct": pd.Series(dtype="float64"),
                "maker_yes_pct": pd.Series(dtype="float64"),
                "maker_no_pct": pd.Series(dtype="float64"),
            }
        )

    def run(self) -> AnalysisOutput:
        """Execute the analysis and return outputs."""
        trade_files = sorted(self.trades_dir.glob("*.parquet")) if self.trades_dir.exists() else []
        if not trade_files:
            df = self._empty_dataframe()
        else:
            with duckdb.connect() as con:
                df = con.execute(
                    """
                    WITH raw_trades AS (
                        SELECT yes_price, no_price, taker_side, count
                        FROM read_parquet(?)
                        WHERE taker_side IN ('yes', 'no')
                          AND count > 0
                    ),
                    role_prices AS (
                        SELECT yes_price AS price, 'taker_yes' AS role, count AS contracts
                        FROM raw_trades
                        WHERE taker_side = 'yes'
                        UNION ALL
                        SELECT no_price AS price, 'taker_no' AS role, count AS contracts
                        FROM raw_trades
                        WHERE taker_side = 'no'
                        UNION ALL
                        SELECT yes_price AS price, 'maker_yes' AS role, count AS contracts
                        FROM raw_trades
                        WHERE taker_side = 'no'
                        UNION ALL
                        SELECT no_price AS price, 'maker_no' AS role, count AS contracts
                        FROM raw_trades
                        WHERE taker_side = 'yes'
                    )
                    SELECT
                        price,
                        COALESCE(SUM(CASE WHEN role = 'taker_yes' THEN contracts ELSE 0 END), 0) AS taker_yes,
                        COALESCE(SUM(CASE WHEN role = 'taker_no' THEN contracts ELSE 0 END), 0) AS taker_no,
                        COALESCE(SUM(CASE WHEN role = 'maker_yes' THEN contracts ELSE 0 END), 0) AS maker_yes,
                        COALESCE(SUM(CASE WHEN role = 'maker_no' THEN contracts ELSE 0 END), 0) AS maker_no
                    FROM role_prices
                    WHERE price BETWEEN 1 AND 99
                    GROUP BY price
                    HAVING SUM(contracts) > 0
                    ORDER BY price
                    """,
                    [[str(p) for p in trade_files]],
                ).df()

        if df.empty:
            df = self._empty_dataframe()
        else:
            # Calculate percentages for 100% stacked bar
            df["total"] = df["taker_yes"] + df["taker_no"] + df["maker_yes"] + df["maker_no"]
            df["taker_yes_pct"] = df["taker_yes"] / df["total"] * 100
            df["taker_no_pct"] = df["taker_no"] / df["total"] * 100
            df["maker_yes_pct"] = df["maker_yes"] / df["total"] * 100
            df["maker_no_pct"] = df["maker_no"] / df["total"] * 100

        fig = self._create_figure(df)
        chart = self._create_chart(df)

        return AnalysisOutput(figure=fig, data=df, chart=chart)

    def _create_figure(self, df: pd.DataFrame) -> plt.Figure:
        """Create the matplotlib figure."""
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(df["price"], df["taker_yes_pct"], width=1, color="#2ecc71", label="Taker YES")
        ax.bar(
            df["price"],
            df["maker_yes_pct"],
            width=1,
            color="#27ae60",
            label="Maker YES",
            bottom=df["taker_yes_pct"],
        )
        ax.bar(
            df["price"],
            df["taker_no_pct"],
            width=1,
            color="#e74c3c",
            label="Taker NO",
            bottom=df["taker_yes_pct"] + df["maker_yes_pct"],
        )
        ax.bar(
            df["price"],
            df["maker_no_pct"],
            width=1,
            color="#c0392b",
            label="Maker NO",
            bottom=df["taker_yes_pct"] + df["maker_yes_pct"] + df["taker_no_pct"],
        )

        ax.set_xlabel("Contract Price (cents)")
        ax.set_ylabel("Share of Volume (%)")
        ax.set_title("YES vs NO by Price: Taker vs Maker Breakdown")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 101, 10))
        ax.legend(loc="upper right")

        plt.tight_layout()
        return fig

    def _create_chart(self, df: pd.DataFrame) -> ChartConfig:
        """Create the chart configuration for web display."""
        chart_data = [
            {
                "price": int(row["price"]),
                "taker_yes": round(float(row["taker_yes_pct"]), 2) if pd.notna(row["taker_yes_pct"]) else None,
                "maker_yes": round(float(row["maker_yes_pct"]), 2) if pd.notna(row["maker_yes_pct"]) else None,
                "taker_no": round(float(row["taker_no_pct"]), 2) if pd.notna(row["taker_no_pct"]) else None,
                "maker_no": round(float(row["maker_no_pct"]), 2) if pd.notna(row["maker_no_pct"]) else None,
            }
            for _, row in df.iterrows()
        ]

        return ChartConfig(
            type=ChartType.STACKED_AREA_100,
            data=chart_data,
            xKey="price",
            yKeys=["taker_yes", "maker_yes", "taker_no", "maker_no"],
            title="YES vs NO Volume by Price",
            yUnit=UnitType.PERCENT,
            xLabel="YES Contract Price",
            yLabel="Share of Volume (%)",
        )
