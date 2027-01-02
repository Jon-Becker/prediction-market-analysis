"""Tests for Hasbrouck VAR(p) impact, order-sign long memory, DFA-1 Hurst, and wallet concentration."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

import src.analysis.comparison.order_flow_persistence_and_impact as mod
from src.common.analysis import Analysis

_REPO = Path(__file__).resolve().parent.parent


def _ref_var(dp: np.ndarray, q: np.ndarray, p: int, horizon: int) -> dict[str, object]:
    lags_m = [np.column_stack((dp[p - j : dp.size - j], q[p - j : dp.size - j])) for j in range(1, p + 1)]
    x, y = np.column_stack([np.ones(dp.size - p)] + lags_m), np.column_stack((dp[p:], q[p:]))
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    sig = ((y - x @ b).T @ (y - x @ b)) / float(dp.size - p - 2 * p - 1)
    comp = np.zeros((2 * p, 2 * p))
    comp[:2, :], comp[2:, : 2 * (p - 1)] = b[1:, :].T, np.eye(2 * (p - 1))
    u11 = math.sqrt(float(sig[1, 1]))
    u01, u00 = float(sig[0, 1]) / u11, math.sqrt(max(float(sig[0, 0]) - float(sig[0, 1]) ** 2 / float(sig[1, 1]), 0.0))
    gam = np.linalg.solve((np.eye(2) - b[1:, :].T.reshape(2, p, 2).sum(axis=1)).T, np.array([1.0, 0.0]))
    irf = np.array([float((np.linalg.matrix_power(comp, k)[:2, :2] @ [u01, u11])[0]) for k in range(horizon + 1)])
    c_inf = float(gam[0] * u01 + gam[1] * u11)
    pv = float((gam[0] * u00) ** 2 + c_inf * c_inf)
    beta, psi_s, tv = np.array([1.0 - gam[0], -gam[1]]), np.array([1.0, 0.0]), 0.0
    for m in range(1500):
        tv += float((beta @ sig) @ beta)
        psi_s = psi_s + np.linalg.matrix_power(comp, m + 1)[:2, :2][0]
        if float(np.linalg.norm(beta := -gam + psi_s)) < 1e-14:
            break
    return {"irf": irf, "cum_irf": np.cumsum(irf), "c_inf": c_inf, "pv": pv, "tv": tv}


def _ref_dfa1(x: np.ndarray, scales: tuple[int, ...]) -> float:
    y, fl = np.cumsum(x - np.mean(x)), []
    for sc in scales:
        t, w = np.arange(sc, dtype=float), y[: (y.size // sc) * sc].reshape(-1, sc)
        p1 = np.polyfit(t, w.T, 1)
        fl.append(math.sqrt(float(np.mean((w - (p1[0][:, None] * t[None, :] + p1[1][:, None])) ** 2))))
    return float(np.polyfit(np.log(scales), np.log(fl), 1)[0])


def _make_dataset(base: Path) -> dict[str, Path]:
    rng, t0 = np.random.default_rng(7), datetime(2026, 1, 1, tzinfo=timezone.utc)
    for k in ("kt", "pt", "pm", "pb"):
        (base / k).mkdir(parents=True, exist_ok=True)
    k_rows, p_rows, toks = [], [], [["t1_y", "t1_n"], ["t2_y", "t2_n"]]
    for j, m in enumerate(("M1", "M2")):
        qk, qp, sk, sp, ty = 0.0, 0.0, 1.0, 1.0, toks[j][0]
        for i in range(260):
            sk = -sk if rng.random() < 0.12 else sk
            qk = 0.65 * qk + 0.0025 * sk + float(rng.normal(0.0, 0.004))
            cnt, yp = int(rng.integers(1, 50)), int(round(np.clip(0.5 + qk, 0.05, 0.95) * 100))
            k_rows.append((m, cnt, t0 + timedelta(seconds=i), yp, "yes" if sk > 0 else "no"))
            sp = -sp if rng.random() < 0.15 else sp
            qp = 0.60 * qp + 0.003 * sp + float(rng.normal(0.0, 0.005))
            ti = t0 + timedelta(seconds=j * 260 + i + 1)
            u = int(round(np.clip(0.45 + qp, 0.05, 0.95) * 1e6)) * 10
            ma, ta, mm, tm = ("0", ty, u, 10_000_000) if sp > 0 else (ty, "0", 10_000_000, u)
            wm, wt = ("0xMM", "0xWhale") if i % 4 else ("0xSelf", "0xSelf")
            p_rows.append((100 + j * 260 + i, 0, ma, ta, mm, tm, ti, wm, wt))
    t_end, kc = t0 + timedelta(seconds=521), "ticker count created_time yes_price taker_side".split()
    pc = "block_number log_index maker_asset_id taker_asset_id maker_amount taker_amount timestamp maker taker".split()
    p_rows.append((999, 0, "t1_y", "t1_n", 10, 20, t_end, "0xBad", "0xBad"))
    p_rows.append((998, 0, "0", "t1_y", 0, 100, t_end, "0xBad", "0xBad"))
    pm_r = [(f"pm{i + 1}", json.dumps(t)) for i, t in enumerate(toks)]
    pb_r = [(100 + i, t0 + timedelta(seconds=i + 1)) for i in range(520)]
    pd.DataFrame(k_rows, columns=kc).to_parquet(base / "kt/k.parquet")
    pd.DataFrame(p_rows, columns=pc).to_parquet(base / "pt/p.parquet")
    pd.DataFrame(pm_r, columns=["id", "clob_token_ids"]).to_parquet(base / "pm/m.parquet")
    pd.DataFrame(pb_r, columns=["block_number", "timestamp"]).to_parquet(base / "pb/b.parquet")
    return {k: base / k for k in ("kt", "pt", "pm", "pb")}


def test_hasbrouck_var_impact_bruteforce_and_panel_isolation():
    rng, q, dp = np.random.default_rng(42), np.zeros(2000), np.zeros(2000)
    for t in range(1, 2000):
        q[t] = 0.72 * q[t - 1] + float(rng.normal())
        dp[t] = (
            0.35 * dp[t - 1] + 0.004 * q[t - 1] - 0.0025 * q[t - 2] + float(rng.normal(0.0, 0.005)) if t >= 2 else 0.0
        )
    got, ref = mod.hasbrouck_var_impact(dp, q, lags=2, horizon=15), _ref_var(dp, q, 2, 15)
    assert got["lags"] == 2 and got["is_stationary"] and 0.0 < got["perm_flow_share"] < 1.0
    assert np.max(np.abs(got["irf"] - ref["irf"])) < 1e-12 and np.max(np.abs(got["cum_irf"] - ref["cum_irf"])) < 1e-12
    assert abs(got["long_run_impact"] - ref["c_inf"]) < 1e-12 and abs(got["perm_var"] - ref["pv"]) < 1e-12
    assert abs(got["transitory_var"] - ref["tv"]) < 1e-12
    assert abs(got["perm_share"] + got["transitory_share"] - 1.0) < 1e-12
    mk_p = np.array(["A"] * 120 + ["B"] * 120)
    dp_p, q_p = rng.normal(0.0, 0.01, 240), rng.choice([-1.0, 1.0], 240)
    dp_p[120] = 50.0
    res_p = mod.hasbrouck_var_impact(dp_p, q_p, lags=1, horizon=5, market_ids=mk_p)
    assert np.isfinite(res_p["irf"]).all() and float(np.max(np.abs(res_p["irf"]))) < 0.05
    assert mod.hasbrouck_var_impact([0.1, 0.2], [1.0, 2.0])["n_obs"] == 0
    with pytest.raises(ValueError):
        mod.hasbrouck_var_impact([0.1, 0.2], [1.0, 2.0], lags=0)


def test_order_sign_long_memory_and_dfa1_bruteforce_and_panel():
    rng, s = np.random.default_rng(123), np.ones(4096)
    for t in range(1, 4096):
        s[t] = -s[t - 1] if rng.random() < 0.12 else s[t - 1]
    lags, dsc = (1, 2, 4, 8, 16, 32, 64), (16, 32, 64, 128, 256, 512)
    lm = mod.order_sign_long_memory(s, rng.lognormal(2.0, 0.5, 4096), lags=lags, dfa_scales=dsc)
    xc = s - np.mean(s)
    exp_acf = np.array([float(np.dot(xc[:-lg], xc[lg:]) / ((s.size - lg) * np.dot(xc, xc) / s.size)) for lg in lags])
    assert np.max(np.abs(lm["acf"] - exp_acf)) < 1e-12 and abs(lm["hurst_dfa"] - _ref_dfa1(s, dsc)) < 1e-12
    assert 0.65 < lm["markov_persistence"] < 0.95 and 0.5 < lm["hurst_dfa"] < 1.0 and lm["gamma"] > 0.0
    s_alt = np.where(np.arange(512) % 2 == 0, 1.0, -1.0)
    s_cat, mk_cat = np.r_[np.ones(512), -np.ones(512)], np.array(["X"] * 512 + ["Y"] * 512)
    assert abs(mod.order_sign_long_memory(s_cat, market_ids=mk_cat)["acf"][0] - 1.0) < 1e-12
    assert abs(mod.order_sign_long_memory(np.r_[s_alt, s_alt], market_ids=mk_cat)["acf"][0] + 1.0) < 1e-12
    h1 = mod.dfa1_hurst(np.r_[s[:512], s[:512]], (16, 32, 64), market_ids=mk_cat)["hurst_dfa"]
    assert abs(h1 - mod.dfa1_hurst(s[:512], (16, 32, 64))["hurst_dfa"]) < 1e-12


def test_wallet_concentration_ctf_pipeline_and_tz_invariance(tmp_path: Path):
    dirs = _make_dataset(tmp_path / "o'brien_dir")
    vw, sw = [100.0, 50.0, 240.0, 60.0, 150.0, 100.0], [1.0, -1.0, 1.0, -1.0, 1.0, 1.0]
    mw = ["0xMM", "0xMM", "0xWhale", "0xSELF", "0xSelf", "0xMM"]
    tw = ["0xT1", "0xSELF", "0xT2", "0xself", "0xself", "0xT3"]
    w_res = mod.wallet_flow_concentration(vw, sw, maker=mw, taker=tw)
    assert w_res["n_makers"] == 3 and w_res["n_takers"] == 4 and w_res["n_active_wallets"] == 6
    assert abs(w_res["self_trade_ratio"] - 210.0 / 700.0) < 1e-12
    assert abs(w_res["maker_imbalance_mean"] - 480.0 / 700.0) < 1e-12
    assert abs(w_res["taker_imbalance_mean"] - 480.0 / 700.0) < 1e-12
    an = mod.OrderFlowPersistenceImpactAnalysis(dirs["kt"], dirs["pt"], dirs["pm"], dirs["pb"], max_lags=3, horizon=12)
    out = an.run()
    assert list(out.data["platform"]) == ["kalshi", "polymarket"] and int(out.data.loc[1, "n_trades"]) == 520
    assert 0.24 < out.data.loc[1, "self_trade_ratio"] < 0.26
    with duckdb.connect() as con:
        p_df = an._load_polymarket(con, include_wallets=True)[0]
    np_w = mod.wallet_flow_concentration(p_df["vol"], p_df["sign"], maker=p_df["maker"], taker=p_df["taker"])
    for k in ("maker_hhi", "taker_hhi", "self_trade_ratio", "maker_imbalance_mean", "taker_imbalance_mean"):
        assert abs(out.data.loc[1, k] - np_w[k]) < 1e-12
    assert json.dumps(asdict(out.chart), allow_nan=False) and json.dumps(out.metadata, allow_nan=False)
    an.save(tmp_path / "saved", formats=["png", "csv", "json"])
    assert (tmp_path / "saved" / "order_flow_persistence_impact.png").exists()
    assert mod.OrderFlowPersistenceImpactAnalysis in Analysis.load(_REPO / "src/analysis")
    out_nb = mod.OrderFlowPersistenceImpactAnalysis(dirs["kt"], dirs["pt"], dirs["pm"], tmp_path / "no_blocks").run()
    out_e = mod.OrderFlowPersistenceImpactAnalysis(tmp_path / "e1", tmp_path / "e2", tmp_path / "e3").run()
    assert len(out_nb.data) == 2 and out_nb.data.loc[1, "n_trades"] == 520 and len(out_e.data) == 2
    assert json.dumps(out_e.metadata, allow_nan=False)
    outs, args = [], f"{str(dirs['kt'])!r},{str(dirs['pt'])!r},{str(dirs['pm'])!r},{str(dirs['pb'])!r}"
    code = f"import json, src.analysis.comparison.order_flow_persistence_and_impact as m; print(json.dumps(m.OrderFlowPersistenceImpactAnalysis({args}).run().metadata, sort_keys=True))"
    for tz in ("UTC", "America/New_York", "Asia/Shanghai"):
        env = {**os.environ, "TZ": tz, "MPLCONFIGDIR": str(tmp_path / "mpl")}
        kw = {"cwd": str(_REPO), "env": env, "capture_output": True, "text": True, "check": True}
        outs.append(subprocess.run([sys.executable, "-c", code], **kw).stdout.strip())
    assert outs[0] == outs[1] == outs[2]
