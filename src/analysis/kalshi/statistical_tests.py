"""Comprehensive statistical tests for paper claims.

Tests the following claims:
1. Trade size: makers > takers (consistency across price levels)
2. YES/NO asymmetry: NO outperforms YES (significance at each price)
3. Category variation: gaps are statistically different
4. Trade size -> performance: regression with proper SEs
5. Maker direction: NO > YES (significance)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_ind

from src.analysis.kalshi.util.categories import CATEGORY_SQL, get_group
from src.common.analysis import Analysis, AnalysisOutput


class StatisticalTestsAnalysis(Analysis):
    """Run comprehensive statistical tests for paper claims."""

    _TRADE_SIZE_COLUMNS = [
        "price_bin",
        "taker_mean",
        "maker_mean",
        "taker_median",
        "maker_median",
        "ratio",
        "u_statistic",
        "p_value",
        "effect_size_r",
        "n_trades",
        "maker_larger",
    ]
    _YES_NO_ASYMMETRY_COLUMNS = [
        "price",
        "yes_win_rate",
        "no_win_rate",
        "diff_pp",
        "yes_ev",
        "no_ev",
        "ev_diff",
        "z_statistic",
        "p_value",
        "yes_n",
        "no_n",
        "no_better",
    ]
    _CATEGORY_GAP_COLUMNS = [
        "comparison",
        "finance_mean",
        "other_mean",
        "diff_pp",
        "t_statistic",
        "p_value",
        "cohens_d",
        "finance_n",
        "other_n",
    ]
    _MAKER_DIRECTION_COLUMNS = [
        "price_range",
        "yes_excess_pp",
        "no_excess_pp",
        "diff_pp",
        "t_statistic",
        "p_value",
        "cohens_d",
        "yes_n",
        "no_n",
        "no_better",
    ]

    def __init__(
        self,
        trades_dir: Path | str | None = None,
        markets_dir: Path | str | None = None,
    ):
        super().__init__(
            name="statistical_tests",
            description="Comprehensive statistical tests for market efficiency claims",
        )
        base_dir = Path(__file__).parent.parent.parent.parent
        self.trades_dir = Path(trades_dir or base_dir / "data" / "kalshi" / "trades")
        self.markets_dir = Path(markets_dir or base_dir / "data" / "kalshi" / "markets")

    def run(self) -> AnalysisOutput:
        """Execute the analysis and return outputs."""
        con = duckdb.connect()
        try:
            results: dict[str, Any] = {}

            # Test 1: Trade Size by Role
            price_bin_df = self._test_trade_size_by_role(con)
            if price_bin_df.empty:
                results["trade_size_consistency"] = {
                    "bins_maker_larger": 0,
                    "bins_total": 0,
                    "bins_significant_p05": 0,
                    "overall_ratio": float("nan"),
                }
            else:
                n_maker_larger = price_bin_df["maker_larger"].sum()
                n_significant = (price_bin_df["p_value"] < 0.05).sum()
                results["trade_size_consistency"] = {
                    "bins_maker_larger": int(n_maker_larger),
                    "bins_total": len(price_bin_df),
                    "bins_significant_p05": int(n_significant),
                    "overall_ratio": float(price_bin_df["ratio"].mean()),
                }

            # Test 2: YES/NO Asymmetry
            asymmetry_df = self._test_yes_no_asymmetry(con)
            if asymmetry_df.empty:
                results["yes_no_asymmetry"] = {
                    "prices_no_better": 0,
                    "prices_total": 0,
                    "prices_significant": 0,
                    "avg_ev_diff": float("nan"),
                }
            else:
                n_no_better = asymmetry_df["no_better"].sum()
                n_significant = (asymmetry_df["p_value"] < 0.05).sum()
                results["yes_no_asymmetry"] = {
                    "prices_no_better": int(n_no_better),
                    "prices_total": len(asymmetry_df),
                    "prices_significant": int(n_significant),
                    "avg_ev_diff": float(asymmetry_df["ev_diff"].mean()),
                }

            # Test 3: Category Comparisons
            pairwise_df = self._test_category_gaps(con)
            if pairwise_df.empty:
                results["category_comparisons"] = {
                    "all_significant_vs_finance": 0,
                    "total_comparisons": 0,
                    "max_cohens_d": float("nan"),
                }
            else:
                results["category_comparisons"] = {
                    "all_significant_vs_finance": int((pairwise_df["p_value"] < 0.05).sum()),
                    "total_comparisons": len(pairwise_df),
                    "max_cohens_d": float(pairwise_df["cohens_d"].abs().max()),
                }

            # Test 4: Trade Size -> Performance
            regression_results = self._test_trade_size_performance(con)
            results["trade_size_regression"] = regression_results

            # Test 5: Maker Direction
            direction_df = self._test_maker_direction(con)
            if direction_df.empty:
                results["maker_direction"] = {
                    "ranges_no_better": 0,
                    "ranges_total": 0,
                    "ranges_significant": 0,
                }
            else:
                n_no_better = direction_df["no_better"].sum()
                n_significant = (direction_df["p_value"] < 0.05).sum()
                results["maker_direction"] = {
                    "ranges_no_better": int(n_no_better),
                    "ranges_total": len(direction_df),
                    "ranges_significant": int(n_significant),
                }
        finally:
            con.close()

        # Build summary DataFrame
        summary_rows = []
        for test_name, test_results in results.items():
            for metric, value in test_results.items():
                summary_rows.append({"test": test_name, "metric": metric, "value": value})

        df = pd.DataFrame(summary_rows)

        # No figure or chart for this analysis
        return AnalysisOutput(figure=None, data=df, chart=None)

    def _test_trade_size_by_role(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        """Test 1: Trade size by role across price levels."""
        trade_size_by_price = con.execute(
            f"""
            WITH resolved_markets AS (
                SELECT ticker FROM '{self.markets_dir}/*.parquet'
                WHERE status = 'finalized' AND result IN ('yes', 'no')
            )
            SELECT
                CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS price,
                t.count * (CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END) / 100.0 AS taker_size,
                t.count * (CASE WHEN t.taker_side = 'yes' THEN t.no_price ELSE t.yes_price END) / 100.0 AS maker_size
            FROM '{self.trades_dir}/*.parquet' t
            INNER JOIN resolved_markets m ON t.ticker = m.ticker
            """
        ).df()

        # Group by price deciles
        trade_size_by_price["price_bin"] = pd.cut(trade_size_by_price["price"], bins=10, labels=False) + 1

        price_bin_results = []
        for price_bin in range(1, 11):
            subset = trade_size_by_price[trade_size_by_price["price_bin"] == price_bin]
            if len(subset) < 100:
                continue

            taker_sizes = subset["taker_size"].values
            maker_sizes = subset["maker_size"].values

            # Mann-Whitney U test (non-parametric)
            u_stat, p_value = mannwhitneyu(maker_sizes, taker_sizes, alternative="greater")

            # Effect size (rank-biserial correlation: +1 when maker > taker, -1 when maker < taker)
            n1, n2 = len(maker_sizes), len(taker_sizes)
            r_effect = (2 * u_stat) / (n1 * n2) - 1

            taker_mean = float(np.mean(taker_sizes))
            maker_mean = float(np.mean(maker_sizes))

            price_bin_results.append(
                {
                    "price_bin": f"{(price_bin - 1) * 10 + 1}-{price_bin * 10}c",
                    "taker_mean": taker_mean,
                    "maker_mean": maker_mean,
                    "taker_median": float(np.median(taker_sizes)),
                    "maker_median": float(np.median(maker_sizes)),
                    "ratio": maker_mean / taker_mean if taker_mean > 0 else float("nan"),
                    "u_statistic": u_stat,
                    "p_value": p_value,
                    "effect_size_r": r_effect,
                    "n_trades": len(subset),
                    "maker_larger": maker_mean > taker_mean,
                }
            )

        return pd.DataFrame(price_bin_results, columns=self._TRADE_SIZE_COLUMNS)

    def _test_yes_no_asymmetry(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        """Test 2: YES/NO asymmetry by price level."""
        yes_no_by_price = con.execute(
            f"""
            WITH resolved_markets AS (
                SELECT ticker, result
                FROM '{self.markets_dir}/*.parquet'
                WHERE status = 'finalized' AND result IN ('yes', 'no')
            ),
            yes_trades AS (
                SELECT
                    t.yes_price AS price,
                    CASE WHEN m.result = 'yes' THEN 1.0 ELSE 0.0 END AS won,
                    t.count AS contracts
                FROM '{self.trades_dir}/*.parquet' t
                INNER JOIN resolved_markets m ON t.ticker = m.ticker
                WHERE t.taker_side = 'yes'
            ),
            no_trades AS (
                SELECT
                    t.no_price AS price,
                    CASE WHEN m.result = 'no' THEN 1.0 ELSE 0.0 END AS won,
                    t.count AS contracts
                FROM '{self.trades_dir}/*.parquet' t
                INNER JOIN resolved_markets m ON t.ticker = m.ticker
                WHERE t.taker_side = 'no'
            )
            SELECT 'YES' AS side, price, won, contracts FROM yes_trades
            UNION ALL
            SELECT 'NO' AS side, price, won, contracts FROM no_trades
            """
        ).df()

        # Test at key price points
        test_prices = [
            1,
            2,
            3,
            4,
            5,
            10,
            15,
            20,
            25,
            50,
            75,
            80,
            85,
            90,
            95,
            96,
            97,
            98,
            99,
        ]
        asymmetry_results = []

        for price in test_prices:
            yes_data = yes_no_by_price[(yes_no_by_price["side"] == "YES") & (yes_no_by_price["price"] == price)]
            no_data = yes_no_by_price[(yes_no_by_price["side"] == "NO") & (yes_no_by_price["price"] == price)]

            if len(yes_data) < 100 or len(no_data) < 100:
                continue

            # For significance: use contract-weighted proportions test
            yes_n = yes_data["contracts"].sum()
            no_n = no_data["contracts"].sum()
            if yes_n <= 0 or no_n <= 0:
                continue

            yes_wins = (yes_data["won"] * yes_data["contracts"]).sum()
            no_wins = (no_data["won"] * no_data["contracts"]).sum()

            # Weighted win rates
            yes_win_rate = yes_wins / yes_n
            no_win_rate = no_wins / no_n

            # Two-proportion z-test
            p_pooled = (yes_wins + no_wins) / (yes_n + no_n)
            se = np.sqrt(p_pooled * (1 - p_pooled) * (1 / yes_n + 1 / no_n))
            z_stat = (no_win_rate - yes_win_rate) / se if se > 0 else 0
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))  # two-tailed

            # EV calculation
            yes_ev = (yes_win_rate * 100 - price) / price * 100  # as percentage
            no_ev = (no_win_rate * 100 - price) / price * 100

            asymmetry_results.append(
                {
                    "price": price,
                    "yes_win_rate": yes_win_rate,
                    "no_win_rate": no_win_rate,
                    "diff_pp": (no_win_rate - yes_win_rate) * 100,
                    "yes_ev": yes_ev,
                    "no_ev": no_ev,
                    "ev_diff": no_ev - yes_ev,
                    "z_statistic": z_stat,
                    "p_value": p_value,
                    "yes_n": int(yes_n),
                    "no_n": int(no_n),
                    "no_better": no_win_rate > yes_win_rate,
                }
            )

        return pd.DataFrame(asymmetry_results, columns=self._YES_NO_ASYMMETRY_COLUMNS)

    def _test_category_gaps(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        """Test 3: Category gap differences."""
        category_trades = con.execute(
            f"""
            WITH resolved_markets AS (
                SELECT ticker, event_ticker, result
                FROM '{self.markets_dir}/*.parquet'
                WHERE status = 'finalized' AND result IN ('yes', 'no')
            )
            SELECT
                {CATEGORY_SQL.replace("event_ticker", "m.event_ticker")} AS category,
                CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS taker_price,
                CASE WHEN t.taker_side = m.result THEN 1.0 ELSE 0.0 END AS taker_won,
                t.count AS contracts
            FROM '{self.trades_dir}/*.parquet' t
            INNER JOIN resolved_markets m ON t.ticker = m.ticker
            """
        ).df()

        category_trades["group"] = category_trades["category"].apply(get_group)

        # Compute taker excess return per trade for each category
        category_trades["taker_excess"] = category_trades["taker_won"] - category_trades["taker_price"] / 100

        # Pairwise comparisons: Finance vs others
        finance_data = category_trades[category_trades["group"] == "Finance"]["taker_excess"].values
        if len(finance_data) < 100:
            return pd.DataFrame(columns=self._CATEGORY_GAP_COLUMNS)

        pairwise_results = []

        # Get unique groups
        groups = category_trades["group"].unique()

        for group in groups:
            if group == "Finance":
                continue
            other_data = category_trades[category_trades["group"] == group]["taker_excess"].values

            if len(other_data) < 100:
                continue

            # Welch's t-test (unequal variances)
            t_stat, p_value = ttest_ind(finance_data, other_data, equal_var=False)
            d = self._cohens_d(finance_data, other_data)

            pairwise_results.append(
                {
                    "comparison": f"Finance vs {group}",
                    "finance_mean": np.mean(finance_data) * 100,
                    "other_mean": np.mean(other_data) * 100,
                    "diff_pp": (np.mean(finance_data) - np.mean(other_data)) * 100,
                    "t_statistic": t_stat,
                    "p_value": p_value,
                    "cohens_d": d,
                    "finance_n": len(finance_data),
                    "other_n": len(other_data),
                }
            )

        df = pd.DataFrame(pairwise_results, columns=self._CATEGORY_GAP_COLUMNS)
        return df.sort_values("diff_pp", ascending=False)

    def _test_trade_size_performance(self, con: duckdb.DuckDBPyConnection) -> dict[str, float]:
        """Test 4: Trade size -> performance relationship."""
        trade_perf = con.execute(
            f"""
            WITH resolved_markets AS (
                SELECT ticker, result
                FROM '{self.markets_dir}/*.parquet'
                WHERE status = 'finalized' AND result IN ('yes', 'no')
            )
            SELECT
                t.count * (CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END) / 100.0 AS trade_size,
                CASE WHEN t.taker_side = 'yes' THEN t.yes_price ELSE t.no_price END AS price,
                CASE WHEN t.taker_side = m.result THEN 1.0 ELSE 0.0 END AS won
            FROM '{self.trades_dir}/*.parquet' t
            INNER JOIN resolved_markets m ON t.ticker = m.ticker
            """
        ).df()

        # Compute excess return
        trade_perf["excess"] = trade_perf["won"] - trade_perf["price"] / 100
        trade_perf["log_size"] = np.log10(trade_perf["trade_size"].clip(lower=0.01))

        # Bin by log trade size
        trade_perf["size_bin"] = pd.cut(trade_perf["log_size"], bins=20)

        # Sample for computational feasibility
        if len(trade_perf) >= 2:
            sample = trade_perf.sample(n=min(1000000, len(trade_perf)), random_state=42)
            pearson_r, pearson_p = pearsonr(sample["log_size"], sample["excess"])
            spearman_r, spearman_p = spearmanr(sample["log_size"], sample["excess"])
        else:
            pearson_r = pearson_p = spearman_r = spearman_p = float("nan")

        # Binned regression
        binned = (
            trade_perf.groupby("size_bin", observed=True)
            .agg({"excess": "mean", "log_size": "mean", "trade_size": ["mean", "count"]})
            .reset_index()
        )
        binned.columns = ["size_bin", "mean_excess", "mean_log_size", "mean_size", "n"]
        binned = binned.dropna()

        if len(binned) < 2 or binned["mean_log_size"].nunique() < 2:
            slope_pp_per_log10 = float("nan")
            r_squared = float("nan")
        else:
            # Weighted linear regression on binned data.
            # np.polyfit(..., w=w) minimizes sum((w_i * (y_i - y_hat_i))^2), so the
            # objective residual weights are w_i^2 = n_i.
            weights = np.sqrt(binned["n"])
            coeffs = np.polyfit(binned["mean_log_size"], binned["mean_excess"], 1, w=weights)
            slope, intercept = coeffs
            slope_pp_per_log10 = float(slope * 100)

            # R-squared under the same WLS weights (w_i^2 = n_i)
            w2 = weights**2
            predicted = slope * binned["mean_log_size"] + intercept
            ss_res = np.sum(w2 * (binned["mean_excess"] - predicted) ** 2)
            ss_tot = np.sum(w2 * (binned["mean_excess"] - np.average(binned["mean_excess"], weights=w2)) ** 2)
            r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        return {
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_r": float(spearman_r),
            "spearman_p": float(spearman_p),
            "slope_pp_per_log10": slope_pp_per_log10,
            "r_squared": r_squared,
        }

    def _test_maker_direction(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        """Test 5: Maker direction performance."""
        maker_direction = con.execute(
            f"""
            WITH resolved_markets AS (
                SELECT ticker, result
                FROM '{self.markets_dir}/*.parquet'
                WHERE status = 'finalized' AND result IN ('yes', 'no')
            ),
            maker_yes AS (
                SELECT
                    t.yes_price AS price,
                    CASE WHEN m.result = 'yes' THEN 1.0 ELSE 0.0 END AS won,
                    t.count AS contracts
                FROM '{self.trades_dir}/*.parquet' t
                INNER JOIN resolved_markets m ON t.ticker = m.ticker
                WHERE t.taker_side = 'no'  -- maker bought YES
            ),
            maker_no AS (
                SELECT
                    t.no_price AS price,
                    CASE WHEN m.result = 'no' THEN 1.0 ELSE 0.0 END AS won,
                    t.count AS contracts
                FROM '{self.trades_dir}/*.parquet' t
                INNER JOIN resolved_markets m ON t.ticker = m.ticker
                WHERE t.taker_side = 'yes'  -- maker bought NO
            )
            SELECT 'YES' AS maker_side, price, won, contracts FROM maker_yes
            UNION ALL
            SELECT 'NO' AS maker_side, price, won, contracts FROM maker_no
            """
        ).df()

        # Test at price ranges
        price_ranges = [(1, 10), (11, 25), (26, 50), (51, 75), (76, 90), (91, 99)]
        direction_results = []

        for low, high in price_ranges:
            yes_data = maker_direction[
                (maker_direction["maker_side"] == "YES")
                & (maker_direction["price"] >= low)
                & (maker_direction["price"] <= high)
            ]
            no_data = maker_direction[
                (maker_direction["maker_side"] == "NO")
                & (maker_direction["price"] >= low)
                & (maker_direction["price"] <= high)
            ]

            if len(yes_data) < 100 or len(no_data) < 100:
                continue

            yes_contracts = yes_data["contracts"].sum()
            no_contracts = no_data["contracts"].sum()
            if yes_contracts <= 0 or no_contracts <= 0:
                continue

            # Compute excess returns
            yes_data = yes_data.copy()
            no_data = no_data.copy()
            yes_data["excess"] = yes_data["won"] - yes_data["price"] / 100
            no_data["excess"] = no_data["won"] - no_data["price"] / 100

            # Weighted means
            yes_excess = (yes_data["excess"] * yes_data["contracts"]).sum() / yes_contracts
            no_excess = (no_data["excess"] * no_data["contracts"]).sum() / no_contracts

            # For significance: sample and run t-test
            yes_sample = np.repeat(
                yes_data["excess"].values,
                yes_data["contracts"].astype(int).clip(upper=100).values,
            )
            no_sample = np.repeat(
                no_data["excess"].values,
                no_data["contracts"].astype(int).clip(upper=100).values,
            )

            if len(yes_sample) < 2 or len(no_sample) < 2:
                continue

            # Subsample if too large
            if len(yes_sample) > 100000:
                yes_sample = np.random.choice(yes_sample, 100000, replace=False)
            if len(no_sample) > 100000:
                no_sample = np.random.choice(no_sample, 100000, replace=False)

            t_stat, p_value = ttest_ind(no_sample, yes_sample, equal_var=False)
            d = self._cohens_d(no_sample, yes_sample)

            direction_results.append(
                {
                    "price_range": f"{low}-{high}c",
                    "yes_excess_pp": yes_excess * 100,
                    "no_excess_pp": no_excess * 100,
                    "diff_pp": (no_excess - yes_excess) * 100,
                    "t_statistic": t_stat,
                    "p_value": p_value,
                    "cohens_d": d,
                    "yes_n": len(yes_data),
                    "no_n": len(no_data),
                    "no_better": no_excess > yes_excess,
                }
            )

        return pd.DataFrame(direction_results, columns=self._MAKER_DIRECTION_COLUMNS)

    @staticmethod
    def _cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
        """Compute Cohen's d effect size."""
        n1, n2 = len(group1), len(group2)
        if n1 < 2 or n2 < 2:
            return 0.0
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return float((np.mean(group1) - np.mean(group2)) / pooled_std) if pooled_std > 0 else 0.0
