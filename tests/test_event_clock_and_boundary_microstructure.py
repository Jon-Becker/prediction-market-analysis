"""Tests for EventClockAndBoundaryMicrostructureAnalysis and core microstructure kernels."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.comparison import event_clock_and_boundary_microstructure as m
from src.common.analysis import Analysis


def _pq(path: Path, cols: dict[str, object]) -> None:
    pd.DataFrame(cols).to_parquet(path)


def _ref_ec(p, v, t, dt):
    def _k4(x):
        r = np.diff(np.log(x))
        return float(np.mean((r - r.mean()) ** 4) / (r.var() ** 2) - 3.0)

    b = np.floor((t - t[0]) / dt).astype(int)
    out = [_k4(p[np.r_[np.flatnonzero(np.diff(b) != 0) + 1, p.size] - 1])]
    bt = min(max(4, int(math.sqrt(p.size))), 256)
    for cw in (np.cumsum(v), np.cumsum(p * v)):
        dv = max(float(cw[-1]) / float(bt), 1e-12)
        idx = np.searchsorted(cw, np.arange(1, int(math.floor(float(cw[-1]) / dv)) + 1) * dv, side="left")
        e = idx[idx < p.size] + 1
        out.append(_k4(p[(np.append(e, p.size) if (not e.size or e[-1] < p.size) else e) - 1]))
    return tuple(out)


def _ref_rv(p, t, dt, mids):
    cc_n, rs_n, chl_n = [], [], []
    for mk in dict.fromkeys(mids.tolist()):
        pm, tm = p[mids == mk], t[mids == mk]
        o = np.argsort(tm, kind="mergesort")
        pm, tm = pm[o], tm[o]
        ch = np.r_[0, np.flatnonzero(np.diff(np.floor((tm - tm[0]) / dt).astype(int)) != 0) + 1]
        en = np.r_[ch[1:], pm.size]
        hi, lo = np.log([pm[a:b].max() for a, b in zip(ch, en)]), np.log([pm[a:b].min() for a, b in zip(ch, en)])
        op, cl, eta = np.log(pm[ch]), np.log(pm[en - 1]), 0.5 * (hi + lo)
        cc_n.extend(np.diff(cl))
        rs_n.extend((hi - cl) * (hi - op) + (lo - cl) * (lo - op))
        chl_n.extend((cl[:-1] - eta[:-1]) * (cl[:-1] - eta[1:]))
    return float(np.mean(np.square(cc_n))), float(np.mean(rs_n)), 4.0 * max(0.0, float(np.mean(chl_n)))


def _ref_br(p):
    q = np.minimum(p[1:], 1.0 - p[1:])
    ent, adp = -q * np.log(q) - (1.0 - q) * np.log1p(-q), np.abs(np.diff(p))
    return float(np.corrcoef(ent, adp)[0, 1]), float(adp[q < 0.05].mean() / adp[q >= 0.15].mean())


def test_event_clock_bruteforce_burst_clustering_and_fallback():
    rng, ts_l, p_l, v_l, t0, p0 = np.random.default_rng(7), [], [], [], 1_700_000_000.0, 0.50
    for _ in range(80):
        for _ in range(28):
            t0, p0 = t0 + 0.8, float(np.clip(p0 + rng.normal(0.0, 0.008), 0.05, 0.95))
            ts_l.append(t0), p_l.append(p0), v_l.append(float(rng.integers(5, 15)))
        t0 += 60.0
        ts_l.append(t0), p_l.append(p0), v_l.append(0.0)
    p, v, t, mids = np.asarray(p_l), np.asarray(v_l), np.asarray(ts_l), np.full(len(p_l), "M0", object)
    ec = m.event_clock_microstructure
    out = ec(p, v, t, calendar_interval_sec=25.0, market_ids=mids)
    rc, rv, rd = _ref_ec(p, v, t, 25.0)
    assert abs(out["calendar"]["excess_kurtosis"] - rc) < 1e-12
    assert abs(out["volume"]["excess_kurtosis"] - rv) < 1e-12 and abs(out["dollar"]["excess_kurtosis"] - rd) < 1e-12
    assert out["calendar_clock_mode"] == "calendar" and out["kurtosis_reduction_vol"] > 0.5
    assert out["kurtosis_reduction_dollar"] > 0.4
    no_t = ec(p, v, None, market_ids=mids)
    assert no_t["calendar_clock_mode"] == "tick" and abs(no_t["calendar"]["n_bars"] - no_t["volume"]["n_bars"]) <= 1
    assert ec(p, v, np.zeros(p.size), calendar_interval_sec=60.0, market_ids=mids)["calendar_clock_mode"] == "tick"
    iso = [None, *pd.to_datetime(t[1:], unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")]
    for bt in (iso, np.r_[np.nan, t[1:]]):
        assert ec(p, v, bt, calendar_interval_sec=25.0)["calendar_clock_mode"] == "calendar"


def test_range_volatility_chl_recovery_and_drift_invariance():
    rng, M, B, K, sig, s = np.random.default_rng(11), 160, 120, 4, 0.01, 0.01
    T, sd_k = B * K, sig / math.sqrt(K)
    p0_m = np.exp(np.log(0.5) + np.cumsum(rng.normal(0.0, sd_k, (T, M)), axis=0))
    pp = np.exp(np.log(0.5) + np.cumsum(rng.normal(0.008 / K, sd_k, (T, M)), axis=0))
    pn = np.exp(np.log(0.5) + np.cumsum(rng.normal(-0.008 / K, sd_k, (T, M)), axis=0))
    p0 = p0_m * (1.0 + np.where(np.arange(T)[:, None] % 2 == 0, 0.5 * s, -0.5 * s))
    t, mids = np.repeat(np.arange(T, dtype=np.float64), M), np.tile(np.array([f"M{i}" for i in range(M)], object), T)
    rv = m.range_volatility_and_chl_spread
    r0, rp, rn = (rv(x.ravel(), t, bar_sec=float(K), market_ids=mids) for x in (p0, pp, pn))
    cc0, rs0, chl0 = _ref_rv(p0.ravel(), t, float(K), mids)
    assert abs(r0["close_to_close_var"] - cc0) < 1e-12 and abs(r0["rogers_satchell_var"] - rs0) < 1e-12
    assert abs(r0["chl_spread_var"] - chl0) < 1e-12 and abs(r0["chl_spread_log"] - s) < 1e-3
    assert abs(r0["chl_spread_prob"] - s * float(np.mean(p0))) < 1e-3 and r0["effective_spread_ticks"] > 0.0
    assert abs(rp["rogers_satchell_vol"] - rn["rogers_satchell_vol"]) < 5e-4
    assert (rp["close_to_close_vol"] - rp["rogers_satchell_vol"]) > 2e-3


def test_binary_entropy_regimes_bruteforce_and_compression():
    p_l, cur, d = [], 0.01, 1.0
    for _ in range(800):
        q = min(cur, 1.0 - cur)
        p_l.append(cur)
        nxt = cur + d * 0.14 * (-q * math.log(q) - (1.0 - q) * math.log(1.0 - q))
        cur, d = (0.99, -1.0) if nxt >= 0.99 else ((0.01, 1.0) if nxt <= 0.01 else (nxt, d))
    br, (rc, rb) = m.binary_entropy_boundary_regimes(np.asarray(p_l)), _ref_br(np.asarray(p_l))
    assert abs(br["entropy_vol_corr"] - rc) < 1e-12 and abs(br["boundary_vol_ratio"] - rb) < 1e-12
    assert br["entropy_vol_corr"] > 0.92 and br["entropy_vol_r2"] > 0.85 and br["boundary_vol_ratio"] < 0.25
    assert sum(br["regimes"][r]["trade_share"] for r in m._REG) == pytest.approx(1.0)


def test_panel_isolation_and_interleaved_markets():
    rng = np.random.default_rng(23)
    p0, v0, t0 = 0.02 + 0.96 * rng.random(60), 10.0 + rng.random(60), 1_700_000_000.0 + np.arange(60) * 5.0
    p1, v1, t1 = 0.02 + 0.96 * rng.random(45), 10.0 + rng.random(45), 1_700_000_000.0 + np.arange(45) * 7.0
    m0, m1 = np.full(60, "A", object), np.full(45, "B", object)
    pc, vc, tc, mc = np.r_[p0, p1], np.r_[v0, v1], np.r_[t0, t1], np.r_[m0, m1]
    ec, rv, br = m.event_clock_microstructure, m.range_volatility_and_chl_spread, m.binary_entropy_boundary_regimes
    e_c = ec(pc, vc, tc, calendar_interval_sec=15.0, market_ids=mc)
    r_c, b_c = rv(pc, tc, bar_sec=15.0, market_ids=mc), br(pc, vc, market_ids=mc)
    na = ec(p0, v0, t0, calendar_interval_sec=15.0, market_ids=m0)["calendar"]["n_bars"]
    nb = ec(p1, v1, t1, calendar_interval_sec=15.0, market_ids=m1)["calendar"]["n_bars"]
    assert e_c["calendar"]["n_bars"] == na + nb and b_c["n_obs"] == 103 and r_c["n_pairs"] == 39
    pm = np.argsort(np.r_[np.arange(60), np.arange(45)], kind="mergesort")
    e_i = ec(pc[pm], vc[pm], tc[pm], calendar_interval_sec=15.0, market_ids=mc[pm])
    r_i, b_i = rv(pc[pm], tc[pm], bar_sec=15.0, market_ids=mc[pm]), br(pc[pm], vc[pm], market_ids=mc[pm])
    assert abs(e_i["volume"]["return_vol"] - e_c["volume"]["return_vol"]) < 1e-12
    assert abs(r_i["chl_spread_log"] - r_c["chl_spread_log"]) < 1e-12
    assert abs(b_i["boundary_vol_ratio"] - b_c["boundary_vol_ratio"]) < 1e-12


def test_ctf_4_directions_pipeline_fallbacks_and_tz_invariance(tmp_path: Path):
    kd, ptd, pmd, pbd, od = (tmp_path / x for x in ("k", "pt", "pm", "pb", "out"))
    [d.mkdir() for d in (kd, ptd, pmd, pbd, od)]
    ts_iso = [(datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i * 10)).isoformat() for i in range(40)]
    yp = [1, 2, 3, 4, 10, 12, 35, 50, 65, 88, 90, 96, 97, 98, 99, 50, 40, 12, 4, 2] * 2
    ts_k, bn = ["yes" if i % 2 == 0 else "no" for i in range(40)], [100 + i for i in range(40)]
    k_d = {"ticker": ["K1"] * 40, "created_time": ts_iso, "yes_price": yp, "taker_side": ts_k}
    _pq(kd / "k.parquet", {**k_d, "count": list(range(10, 50))})
    _pq(pmd / "m.parquet", {"id": ["P1"], "clob_token_ids": [json.dumps(["TY", "TN"])]})
    _pq(pbd / "b.parquet", {"block_number": bn, "timestamp": ts_iso})
    probs = [0.02, 0.03, 0.04, 0.04, 0.20, 0.45, 0.55, 0.70, 0.88, 0.92] * 4
    mamts, tamts, ma, ta = [10_000_000] * 40, [0] * 40, [""] * 40, ["TY"] * 40
    for i, pr in enumerate(probs):
        is0, m0 = i % 4 < 2, i % 2 == 0
        t_amt = int(1e7 / (pr if is0 else 1.0 - pr))
        mamts[i], tamts[i] = (10_000_000, t_amt) if m0 else (t_amt, 10_000_000)
        ma[i], ta[i] = ("0", "TY" if is0 else "TN") if m0 else ("TY" if is0 else "TN", "0")
    t_d = {"block_number": bn, "maker_asset_id": ma, "taker_asset_id": ta, "maker_amount": mamts, "taker_amount": tamts}
    _pq(ptd / "t.parquet", {**t_d, "log_index": list(range(40))})
    A = m.EventClockAndBoundaryMicrostructureAnalysis
    an = A(kd, ptd, pmd, pbd, 30.0, 30.0)
    res = an.run()
    pm_br = res.metadata["polymarket"]["boundary_regimes"]
    assert A in Analysis.load() and res.data.shape == (2, 39) and len(asdict(res.chart)["data"]) == 3
    assert pm_br["n_obs"] == 39 and pm_br["regimes"]["near_resolution"]["buy_vol_share"] == pytest.approx(8.0 / 15.0)
    with m.duckdb.connect() as _c:
        assert an._load_polymarket(_c)["sign"].iloc[:4].tolist() == [-1.0, 1.0, 1.0, -1.0]
    assert json.dumps(res.metadata, allow_nan=False)
    assert {"png", "csv", "json"} <= set(an.save(od, formats=["png", "csv", "json"]))
    _pq(ptd / "t.parquet", {**t_d, "timestamp": ts_iso})
    fb1 = A(kd, ptd, pmd, tmp_path / "nb", 30.0, 30.0).run().metadata["polymarket"]["event_clock"]
    assert fb1["calendar_clock_mode"] == "calendar"
    _pq(ptd / "t.parquet", t_d)
    assert A(kd, ptd, pmd, tmp_path / "nb", 30.0, 30.0).run().metadata["polymarket"]["boundary_regimes"]["n_obs"] == 39
    emp = A(tmp_path / "x", tmp_path / "y", tmp_path / "z", tmp_path / "w").run()
    assert emp.data.shape == (2, 39) and json.dumps(emp.metadata, allow_nan=False)
    code = f"import json; from src.analysis.comparison import event_clock_and_boundary_microstructure as m; print(json.dumps(m.EventClockAndBoundaryMicrostructureAnalysis({str(kd)!r},{str(ptd)!r},{str(pmd)!r},{str(pbd)!r},30.0,30.0).run().metadata, sort_keys=True))"
    kw, tzs = {"check": True, "capture_output": True, "text": True}, ("UTC", "America/New_York", "Asia/Tokyo")
    outs = [subprocess.run([sys.executable, "-c", code], **kw, env={**os.environ, "TZ": z}).stdout.strip() for z in tzs]
    assert outs[0] == outs[1] == outs[2]
