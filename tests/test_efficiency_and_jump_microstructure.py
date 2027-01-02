"""Tests for cross-platform efficiency, jump-diffusion, and order-flow microstructure analysis."""

from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis.comparison import efficiency_and_jump_microstructure as mod
from src.common.analysis import Analysis


def _bf_vr(r: np.ndarray, q: int) -> tuple[float, float, float]:
    t, a = r.size, r - np.mean(r)
    p = np.concatenate(([0.0], np.cumsum(a)))
    vc = np.sum((p[q:] - p[:-q]) ** 2) / (q * (t - q + 1) * (1.0 - q / t))
    d1 = np.sum(a * a) ** 2
    th = sum(((2.0 * (q - j) / q) ** 2) * np.sum(a[j:] ** 2 * a[:-j] ** 2) / d1 for j in range(1, q))
    vr = vc / (np.sum(a * a) / (t - 1))
    return vr, th, (vr - 1.0) / math.sqrt(th)


def _bf_kyle(dp: np.ndarray, qv: np.ndarray, max_lag: int, intercept: bool) -> tuple[float, float, float]:
    x = np.column_stack([np.ones(dp.size), qv]) if intercept else qv[:, None]
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ dp)
    g = x * (dp - x @ beta)[:, None]
    s = g.T @ g
    for lag in range(1, max_lag + 1):
        gl = g[lag:].T @ g[:-lag]
        s = s + (1.0 - lag / (max_lag + 1.0)) * (gl + gl.T)
    cov = xtx_inv @ s @ xtx_inv
    i = 1 if intercept else 0
    return float(beta[i]), float(beta[0] if intercept else 0.0), float(math.sqrt(cov[i, i]))


def _bf_vpin(dp: np.ndarray, vol: np.ndarray, vs: float, window: int) -> np.ndarray:
    sig = float(np.std(dp, ddof=1))
    cdf = np.array([0.5 * math.erfc(-float(x) / (sig * math.sqrt(2.0))) if sig > 0 else 0.5 for x in dp])
    na = int(math.floor(float(np.sum(vol)) / vs + 1e-12))
    b_buy, b_sell, bi, rem = [0.0] * na, [0.0] * na, 0, vs
    for v, bv in zip(vol, vol * cdf):
        left = float(v)
        while left > 1e-15 and bi < na:
            tk = min(left, rem)
            b_buy[bi] += float(bv) * (tk / float(v))
            b_sell[bi] += float(v - bv) * (tk / float(v))
            left, rem = left - tk, rem - tk
            if rem <= 1e-15:
                bi, rem = bi + 1, vs
    im = [abs(b_buy[i] - b_sell[i]) / vs for i in range(na)]
    return np.array([sum(im[i : i + window]) / window for i in range(len(im) - window + 1)])


def test_lo_mackinlay_exact_and_regimes() -> None:
    rng = np.random.default_rng(42)
    iid = rng.normal(0.0, 0.01, 600)
    for row in mod.lo_mackinlay_variance_ratio(iid, (2, 4, 8, 16)).itertuples():
        vr, th, zs = _bf_vr(iid, int(row.horizon))
        assert abs(row.variance_ratio - vr) < 1e-12 and abs(row.theta_hat - th) < 1e-12
        assert abs(row.z_star - zs) < 1e-12 and abs(row.p_value - math.erfc(abs(zs) / math.sqrt(2.0))) < 1e-12
    mr = np.zeros(800)
    for i in range(1, 800):
        mr[i] = -0.45 * mr[i - 1] + rng.normal(0.0, 0.01)
    assert mod.lo_mackinlay_variance_ratio(mr, (2, 4)).iloc[0]["regime"] == "mean_reverting"
    r1, r2 = rng.normal(0.01, 0.02, 120), rng.normal(-0.02, 0.03, 80)
    panel = mod.lo_mackinlay_variance_ratio(np.concatenate([r1, r2]), (2, 4, 8), market_ids=["A"] * 120 + ["B"] * 80)
    assert np.all(np.isfinite(panel["variance_ratio"].to_numpy()))
    s4 = np.tile([-1.0, 1.0, -1.0, 1.0], 20) * (0.75**0.5 * np.std(r1, ddof=1))
    v4 = mod.lo_mackinlay_variance_ratio(np.r_[r1, s4], (4,), market_ids=["A"] * 120 + [i // 4 for i in range(80)])
    assert (
        abs(v4["variance_ratio"].iloc[0] - mod.lo_mackinlay_variance_ratio(r1, (4,))["variance_ratio"].iloc[0]) < 1e-12
    )
    assert mod.lo_mackinlay_variance_ratio([0.01], (2, 4)).iloc[0]["regime"] == "insufficient_data"
    with pytest.raises(ValueError):
        mod.lo_mackinlay_variance_ratio(iid, (1,))


def test_jump_diffusion_kyle_roll_and_vpin() -> None:
    r = np.array([0.01, -0.01, 0.01, -0.15, 0.02, 0.08])
    jd = mod.jump_diffusion_decomposition(r)
    assert abs(jd["rv"] - float(np.sum(r * r))) < 1e-12
    assert abs(jd["bv"] - (0.5 * math.pi * float(np.sum(np.abs(r[1:]) * np.abs(r[:-1]))))) < 1e-12
    assert jd["jump_var"] > 0.0 and jd["semivar_asymmetry"] < 0.0
    assert mod.jump_diffusion_decomposition([])["rel_jump_share"] is None
    rng = np.random.default_rng(7)
    qv = 5.0 + rng.normal(0.0, 2.0, 250)
    dp = 0.02 + 0.003 * qv + rng.normal(0.0, 0.01, 250)
    for intercept in (True, False):
        res = mod.kyle_lambda_nw(dp, qv, max_lag=6, fit_intercept=intercept)
        bl, b0, bse = _bf_kyle(dp, qv, 6, intercept)
        assert abs(res["lambda"] - bl) < 1e-12 and abs(res["intercept"] - b0) < 1e-12
        assert abs(res["se_nw"] - bse) < 1e-12 and abs(res["t_stat_nw"] - bl / bse) < 1e-12
    bounce = np.array([0.01, -0.01] * 50 + [0.01])
    rl = mod.roll_implied_spread(bounce)
    assert rl["cov1"] < 0.0 and abs(rl["spread"] - 2.0 * math.sqrt(-rl["cov1"])) < 1e-12
    assert mod.roll_implied_spread(np.linspace(0.0, 1.0, 20))["spread"] == 0.0
    dp_v = rng.normal(0.0, 0.02, 400)
    dp_v[10], vol_v = 0.25, rng.uniform(5.0, 40.0, 400)
    vol_v[5] = 350.0  # whale trade spanning multiple volume buckets
    vs = float(np.sum(vol_v)) / 50.0
    got = mod.volume_clock_vpin(dp_v, vol_v, bucket_volume=vs, n_buckets=50, window=20)
    ref = _bf_vpin(dp_v, vol_v, vs, 20)
    assert got["vpin"].size == ref.size and float(np.max(np.abs(got["vpin"] - ref))) < 1e-12
    assert abs(mod.amihud_illiquidity([0.02, 0.04], [10.0, 0.0]) - 0.002) < 1e-12
    assert abs(mod.volume_concentration([10.0] * 4)["gini"]) < 1e-12
    conc = mod.volume_concentration([1.0] * 9 + [90.0])
    assert abs(conc["top_10pct_share"] - 90.0 / 99.0) < 1e-12 and conc["gini"] > 0.8


def test_regular_buckets_and_analysis_end_to_end(
    kalshi_trades_dir, polymarket_trades_dir, polymarket_markets_dir, polymarket_blocks_dir, tmp_path
) -> None:
    dp, bv, bp = mod.regular_bucket_returns(
        [0, 10, 45, 70, 125, 185], [0.5, 0.52, 0.55, 0.54, 0.58, 0.6], [10, 20, 5, 15, 30, 10], 60.0
    )
    assert np.allclose(dp, [0.04, 0.04, 0.02]) and np.allclose(bv, [15, 30, 10]) and np.allclose(bp, [0.54, 0.58, 0.6])
    assert mod.EfficiencyJumpMicrostructureAnalysis in Analysis.load()
    an = mod.EfficiencyJumpMicrostructureAnalysis(
        kalshi_trades_dir, polymarket_trades_dir, polymarket_markets_dir, polymarket_blocks_dir
    )
    out = an.run()
    try:
        assert isinstance(out.figure, plt.Figure) and len(out.figure.axes) == 3
        assert set(out.data["platform"]) == {"kalshi", "polymarket"} and set(out.data["horizon"]) == {2, 4, 8, 16}
        json.dumps(out.chart.to_dict(), allow_nan=False)
        json.dumps(out.metadata, allow_nan=False)
        assert out.metadata["kalshi_microstructure"]["concentration"]["n_trades"] > 0
        assert out.metadata["polymarket_microstructure"]["concentration"]["n_trades"] == 10
        assert len(out.metadata["bucket_comparison"]) == 10
        saved = an.save(tmp_path, formats=["png", "csv", "json"])
        assert len(saved) == 3 and all(tmp_path.joinpath(p).stat().st_size > 0 for p in saved.values())
        qroot = tmp_path / "o'brien" / "dir's"
        for src_d, sub in ((kalshi_trades_dir, "k"), (polymarket_trades_dir, "pt"), (polymarket_markets_dir, "pm")):
            (qroot / sub).mkdir(parents=True)
            pd.read_parquet(next(src_d.glob("*.parquet"))).to_parquet(qroot / sub / "d.parquet")
        res_q = mod.EfficiencyJumpMicrostructureAnalysis(qroot / "k", qroot / "pt", qroot / "pm", tmp_path / "nb").run()
        plt.close(res_q.figure)
        assert res_q.metadata["variance_ratio"]["polymarket"]["mode"] == "trade_level"
        json.dumps(res_q.chart.to_dict(), allow_nan=False)
        pm_dir, pt_dir = tmp_path / "pm_norm", tmp_path / "pt_norm"
        for d in (pm_dir, pt_dir):
            d.mkdir()
        pd.DataFrame([{"id": "m1", "clob_token_ids": json.dumps(["yes1", "no1"])}]).to_parquet(pm_dir / "m.parquet")
        pt_c = ["block_number", "maker_asset_id", "taker_asset_id", "maker_amount", "taker_amount"]
        pt_v = [(1, "0", "yes1", 500000, 1000000), (2, "no1", "0", 1000000, 400000), (3, "yes1", "0", 1000000, 700000)]
        pt_v.append((4, "yes1", "no1", 500000, 500000))
        pd.DataFrame(pt_v, columns=pt_c).to_parquet(pt_dir / "t.parquet")
        with mod.duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            an_m = mod.EfficiencyJumpMicrostructureAnalysis(polymarket_markets_dir=pm_dir, polymarket_trades_dir=pt_dir)
            pdf = an_m._load_polymarket(con)
        assert np.allclose(pdf["prob"].to_numpy(), [0.5, 0.6, 0.7]) and np.allclose(pdf["sign"], [-1.0, -1.0, 1.0])
        empty = mod.EfficiencyJumpMicrostructureAnalysis(tmp_path / "nk", tmp_path / "npt", tmp_path / "npm").run()
        plt.close(empty.figure)
        assert empty.data["variance_ratio"].isna().all()
        json.dumps(empty.chart.to_dict(), allow_nan=False)
    finally:
        plt.close(out.figure)
