"""Tests for cross-platform Hayashi-Yoshida lead-lag and calibration microstructure analysis."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.analysis.comparison import cross_platform_microstructure as cpm
from src.common.analysis import Analysis, AnalysisOutput


def _bruteforce_hy(tx: np.ndarray, vx: np.ndarray, ty: np.ndarray, vy: np.ndarray, lag: float) -> float:
    dx, dy, uy = np.diff(vx), np.diff(vy), ty - lag
    ov = (tx[:-1, None] < uy[None, 1:]) & (uy[None, :-1] < tx[1:, None])
    return float(np.sum((dx[:, None] * dy[None, :])[ov]))


def test_hy_synchronous_analytical():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    x = np.array([0.0, 1.0, 3.0, 2.0, 5.0])  # dx=[1,2,-1,3], dy=[2,4,-2,6], sum(dx^2)=15
    y = 2.0 * x + 3.0
    assert abs(cpm.hayashi_yoshida_covariance(t, x, t, y, 0.0) - 30.0) < 1e-12
    assert abs(cpm.hayashi_yoshida_covariance(t, x, t, y, timedelta(seconds=0)) - 30.0) < 1e-12
    assert abs(cpm.hayashi_yoshida_covariance(t, x, t, y, 0.5) - 24.0) < 1e-12
    assert abs(cpm.hayashi_yoshida_covariance(t, x, t, y, 3.0) - 6.0) < 1e-12
    assert abs(cpm.hayashi_yoshida_covariance(t, x, t, y, 4.0) - 0.0) < 1e-12
    df, summary = cpm.hayashi_yoshida_lead_lag(t, x, t, 0.5 * x, lags=[-1.0, 0.0, 1.0])
    assert abs(summary["zero_lag_corr"] - 1.0) < 1e-12 and summary["optimal_lag"] == 0.0 and len(df) == 3
    df2, s2 = cpm.hayashi_yoshida_lead_lag(t, x, t, 0.5 * x, lags=[1.0, -1.0])
    assert abs(s2["zero_lag_corr"] - 1.0) < 1e-12 and len(df2) == 2
    assert (
        abs(cpm.hayashi_yoshida_covariance(t, x, t, y, 1.0) - cpm.hayashi_yoshida_covariance(t, y, t, x, -1.0)) < 1e-12
    )


def test_hy_matches_bruteforce_and_recovers_lead_lag():
    rng = np.random.default_rng(2027)
    lags = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    for n, m, true_lag in ((90, 75, 2.0), (70, 95, -1.0)):
        tx = np.cumsum(rng.exponential(0.4, size=n))
        ty = np.cumsum(rng.exponential(0.4, size=m))
        grid = np.linspace(0.0, min(tx[-1], ty[-1]) - 5.0, 4000)
        latent = np.cumsum(rng.normal(0.0, 0.05, size=grid.size))
        x = np.interp(tx, grid, latent) + rng.normal(0.0, 0.01, size=n)
        y = np.interp(ty - true_lag, grid, latent) + rng.normal(0.0, 0.01, size=m)
        tx_c, vx_c = cpm._clean(tx, x)
        ty_c, vy_c = cpm._clean(ty, y)
        ref = np.array([_bruteforce_hy(tx_c, vx_c, ty_c, vy_c, float(lg)) for lg in lags])
        assert float(np.max(np.abs(cpm._hy_covs(tx_c, vx_c, ty_c, vy_c, lags) - ref))) < 1e-12
        _, summary = cpm.hayashi_yoshida_lead_lag(tx, x, ty, y, lags=np.linspace(-4.0, 4.0, 33))
        assert summary["optimal_lag"] is not None and abs(summary["optimal_lag"] - true_lag) <= 0.5

    t_dup = np.array([2.0, 0.0, 1.0, 1.0, 3.0, 2.0])
    x_dup = np.array([4.0, 0.0, 2.0, 4.0, 6.0, 8.0])
    y_dup = np.array([1.0, 0.0, 2.0, 3.0])
    assert abs(cpm.hayashi_yoshida_covariance(t_dup, x_dup, y_dup, y_dup, 0.0) - 6.0) < 1e-12


def test_epps_attenuation_async_poisson():
    rng = np.random.default_rng(42)
    z1 = rng.normal(0.0, 1.0, size=200_000)
    z2 = 0.90 * z1 + np.sqrt(1.0 - 0.90**2) * rng.normal(0.0, 1.0, size=200_000)
    w1, w2 = np.cumsum(z1), np.cumsum(z2)
    tx = np.sort(rng.uniform(0.0, 1000.0, size=600))
    ty = np.sort(rng.uniform(0.0, 1000.0, size=600))
    x, y = w1[(tx * 200).astype(int)], w2[(ty * 200).astype(int)]
    df, summary = cpm.hayashi_yoshida_lead_lag(tx, x, ty, y, lags=[0.0], locf_grid_step=0.5)
    assert summary["zero_lag_corr"] > 0.70 and summary["locf_zero_lag_corr"] < 0.40
    assert summary["epps_attenuation"] > 0.30 and len(df) == 1
    assert cpm.locf_grid_correlation(tx, x, ty, y, 0.5, 0.0) == pytest.approx(summary["locf_zero_lag_corr"])


def test_mixed_timezone_alignment():
    t_naive = [datetime(2024, 6, 1, 12, 0, s) for s in (0, 2, 5, 9)]
    t_iso = ["2024-06-01T12:00:01+00:00", "2024-06-01T12:00:03Z", "2024-06-01T12:00:06+00:00", "2024-06-01T12:00:10Z"]
    t_utc = [datetime(2024, 6, 1, 12, 0, s, tzinfo=timezone.utc) for s in (1, 3, 6, 10)]
    x, y = [0.4, 0.5, 0.3, 0.7], [0.45, 0.52, 0.28, 0.66]
    c_num = cpm.hayashi_yoshida_covariance([0.0, 2.0, 5.0, 9.0], x, [1.0, 3.0, 6.0, 10.0], y, lag=1.0)
    assert abs(cpm.hayashi_yoshida_covariance(t_naive, x, t_iso, y, lag=1.0) - c_num) < 1e-12
    assert abs(cpm.hayashi_yoshida_covariance(t_naive, x, t_utc, y, lag=1.0) - c_num) < 1e-12


def test_calibration_metrics_exact():
    bdf = pd.DataFrame(
        {
            "bucket_idx": [1, 8],
            "trade_count": [10, 30],
            "total_volume": [30.0, 10.0],
            "implied_prob": [0.2, 0.8],
            "win_rate": [0.3, 0.7],
            "brier_score": [0.13, 0.17],
            "log_loss": [0.52, 0.61],
            "vol_implied_prob": [0.2, 0.8],
            "vol_win_rate": [0.4, 0.5],
            "vol_weighted_brier": [0.16, 0.25],
            "vol_weighted_log_loss": [0.55, 0.70],
        }
    )
    m = cpm.compute_calibration_metrics(bdf)
    assert m["trade_count"] == 40 and m["total_volume"] == pytest.approx(40.0)
    assert m["brier_score"] == pytest.approx((10 * 0.13 + 30 * 0.17) / 40)
    assert m["log_loss"] == pytest.approx((10 * 0.52 + 30 * 0.61) / 40)
    assert m["ece"] == pytest.approx(0.10) and m["miscalibration"] == pytest.approx(-0.05)
    assert m["vol_weighted_brier"] == pytest.approx((30 * 0.16 + 10 * 0.25) / 40)
    assert m["vol_weighted_log_loss"] == pytest.approx((30 * 0.55 + 10 * 0.70) / 40)
    assert m["vol_weighted_ece"] == pytest.approx((30 * 0.2 + 10 * 0.3) / 40)
    assert m["vol_weighted_miscalibration"] == pytest.approx((30 * 0.2 + 10 * (-0.3)) / 40)
    assert cpm.compute_calibration_metrics(pd.DataFrame())["trade_count"] == 0


def test_edge_cases_and_empty_inputs(tmp_path: Path):
    assert np.isnan(cpm.hayashi_yoshida_covariance([1.0], [0.5], [1.0, 2.0], [0.5, 0.6]))
    assert cpm.hayashi_yoshida_covariance([1.0, 2.0], [0.5, 0.5], [1.0, 2.0], [0.4, 0.6]) == 0.0
    assert np.isnan(cpm.hayashi_yoshida_covariance([1.0, 2.0], [0.1, 0.9], [1.0, 2.0], [0.2, 0.8], lag=np.nan))
    df_c, sum_c = cpm.hayashi_yoshida_lead_lag([1.0, 2.0, 3.0], [0.5, 0.5, 0.5], [1.0, 2.0, 3.0], [0.2, 0.5, 0.8])
    assert df_c["hy_corr"].isna().all() and sum_c["optimal_lag"] is None
    assert np.isnan(cpm.locf_grid_correlation([1.0, 2.0], [0.5, 0.5], [1.0, 2.0], [0.4, 0.6], 0.5))

    missing = tmp_path / "quote's_missing"
    out = cpm.CrossPlatformMicrostructureAnalysis(missing, missing, missing, missing, missing).run()
    assert isinstance(out, AnalysisOutput) and isinstance(out.figure, Figure)
    assert out.data is not None and out.data.empty and "NaN" not in out.chart.to_json()
    plt.close(out.figure)


def test_plugin_discovery_run_save_and_pairs(all_fixture_dirs: dict[str, Path], tmp_path: Path):
    assert cpm.CrossPlatformMicrostructureAnalysis in Analysis.load()
    q_k = tmp_path / "kalshi's_trades"
    q_k.mkdir()
    pd.read_parquet(all_fixture_dirs["kalshi_trades_dir"] / "trades.parquet").to_parquet(q_k / "t.parquet")
    kw = {
        k: all_fixture_dirs[k]
        for k in ("kalshi_markets_dir", "polymarket_trades_dir", "polymarket_markets_dir", "polymarket_blocks_dir")
    }
    kw["kalshi_trades_dir"] = q_k

    out = cpm.CrossPlatformMicrostructureAnalysis(**kw, market_pairs={"MKT-A": "market_a"}).run()
    assert isinstance(out.figure, Figure) and isinstance(out.data, pd.DataFrame)
    assert out.metadata["lead_lag"]["mode"] == "paired" and "MKT-A::market_a" in out.metadata["pair_lead_lag"]
    for p in ("kalshi", "polymarket"):
        cal = out.metadata["calibration"][p]
        assert cal["trade_count"] > 0 and 0.0 < cal["brier_score"] < 1.0 and 0.0 < cal["log_loss"] < 10.0
        assert 0.0 <= cal["ece"] < 1.0 and out.metadata["calibration_comparison"]
    assert "NaN" not in out.chart.to_json()
    plt.close(out.figure)

    saved = cpm.CrossPlatformMicrostructureAnalysis(**kw).save(tmp_path / "out", formats=["png", "csv", "json"])
    assert set(saved) == {"png", "csv", "json"} and all(p.stat().st_size > 0 for p in saved.values())
    assert json.loads(saved["json"].read_text(encoding="utf-8"))["type"] == "line"

    no_blk = cpm.CrossPlatformMicrostructureAnalysis(**{**kw, "polymarket_blocks_dir": tmp_path / "no_blocks"}).run()
    assert no_blk.metadata["calibration"]["polymarket"]["trade_count"] > 0
    assert no_blk.metadata["lead_lag"]["optimal_lag"] is None
    plt.close(no_blk.figure)
