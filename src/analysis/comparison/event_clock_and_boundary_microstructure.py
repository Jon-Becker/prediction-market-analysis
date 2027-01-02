"""Cross-platform event-clock microstructure, range volatility & CHL spread, and binary boundary regimes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Union

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import line_chart

_Dir, _BASE = Union[Path, str, None], Path(__file__).parent.parent.parent.parent
_LN2, _GK_C = math.log(2.0), 2.0 * math.log(2.0) - 1.0
_REG, _RLBL = ("near_resolution", "longshot", "mid_range"), ("Near-Resolution", "Longshot", "Mid-Range")
_EMPTY, _BK = ["market_id", "ts", "prob", "sign", "vol"], ("open", "high", "low", "close", "duration", "seg_id")
_CK = "n_bars n_returns return_vol skewness excess_kurtosis acf_1 vr_2 vr_4 duration_cv".split()
_ECK = "calendar volume dollar calendar_clock_mode kurtosis_reduction_vol kurtosis_reduction_dollar calendar_to_vol_vol_ratio".split()
_RGK = "n_trades trade_share volume_share mean_abs_dp mean_volume buy_vol_share mean_entropy".split()
_BKEYS = "n_obs mean_entropy mean_abs_dp entropy_vol_corr entropy_vol_slope entropy_vol_r2 boundary_vol_ratio".split()
_RK = "close_to_close_var close_to_close_vol parkinson_var parkinson_vol garman_klass_var garman_klass_vol rogers_satchell_var rogers_satchell_vol range_to_close_vol_ratio chl_spread_var chl_spread_log chl_spread_prob tick_size_est effective_spread_ticks".split()
_OK = "platform n_trades calendar_clock_mode cal_n_bars cal_kurtosis cal_return_vol cal_vr_2 vol_n_bars vol_kurtosis vol_return_vol vol_duration_cv dollar_n_bars dollar_kurtosis dollar_return_vol dollar_duration_cv kurtosis_reduction_vol kurtosis_reduction_dollar calendar_to_vol_vol_ratio cc_vol parkinson_vol gk_vol rs_vol range_to_close_vol_ratio chl_spread_log chl_spread_prob tick_size_est effective_spread_ticks mean_entropy mean_abs_dp entropy_vol_corr entropy_vol_slope entropy_vol_r2 boundary_vol_ratio near_res_trade_share near_res_mean_abs_dp longshot_trade_share longshot_mean_abs_dp mid_range_trade_share mid_range_mean_abs_dp".split()
_C0 = {**dict.fromkeys(_CK, math.nan), "n_bars": 0, "n_returns": 0}
_E0 = dict(zip(_ECK, (dict(_C0), dict(_C0), dict(_C0), "tick", math.nan, math.nan, math.nan)))


def _cf(v: Any) -> float | None:
    return fv if (v is not None and math.isfinite(fv := float(v))) else None


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.einsum("i,i->", a, b))


def _san(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_san(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return int(o) if isinstance(o, (int, np.integer)) else (_cf(o) if isinstance(o, (float, np.floating)) else o)


def _to_sec(ts: Any, n: int) -> np.ndarray | None:
    if ts is None or n == 0:
        return None
    arr = np.asarray(ts)
    if arr.ndim != 1 or arr.size != n:
        raise ValueError("timestamps must match len(prices)")
    is_n = np.issubdtype(arr.dtype, np.number)
    dt = arr if (is_n or np.issubdtype(arr.dtype, np.datetime64)) else pd.to_datetime(arr, utc=True)
    dn = dt.tz_localize(None) if getattr(dt, "tz", None) is not None else dt
    ns = None if is_n else dn.astype("datetime64[ns]").view("int64")
    sec = arr.astype(np.float64) if is_n else np.where(ns == np.iinfo(np.int64).min, np.nan, ns / 1e9)
    return sec if (bool(np.any(fin := np.isfinite(sec))) and float(np.ptp(sec[fin])) > 0.0) else None


def _prep(p, ok, mk, t, *ex):
    if mk is not None and (mk.ndim != 1 or mk.size != p.size):
        raise ValueError("market_ids must match len(prices)")
    pf, mkf, tf = p[ok], (None if mk is None else mk[ok]), (None if t is None else t[ok])
    exf = [None if a is None else a[ok] for a in ex]
    st, en = np.array([0], dtype=np.int64), np.array([pf.size], dtype=np.int64)
    if mkf is not None and pf.size:
        c_st = np.flatnonzero(np.r_[True, mkf[1:] != mkf[:-1]])
        if np.unique(mkf[c_st]).size < c_st.size:
            om = np.argsort(mkf, kind="mergesort")
            pf, mkf, tf = pf[om], mkf[om], (None if tf is None else tf[om])
            exf = [None if a is None else a[om] for a in exf]
            c_st = np.flatnonzero(np.r_[True, mkf[1:] != mkf[:-1]])
        st, en = c_st.astype(np.int64), np.r_[c_st[1:], pf.size].astype(np.int64)
    return (pf, tf, st, en, *exf)


def _build_bars(p, v, t, st, en, clk: str, dt: float, thr: float | None, nb=None):
    cols, modes = [], set()
    for sid, (a, b) in enumerate(zip(st, en)):
        pm, vm, tm = p[a:b], v[a:b], (None if t is None else t[a:b])
        if tm is not None and bool(np.any(np.diff(tm) < 0.0)):
            om = np.argsort(tm, kind="mergesort")
            pm, vm, tm = pm[om], vm[om], tm[om]
        n_m, bt = pm.size, (nb if nb is not None else int(min(max(4, int(math.sqrt(pm.size))), 256)))
        has_t, used = (tm is not None and float(tm[-1] - tm[0]) > 0.0), ("tick" if clk == "calendar" else clk)
        w = vm if clk == "volume" else pm * vm
        cw, d_m = np.cumsum(w), np.empty(0)
        if clk == "calendar" and has_t:
            bid = np.floor((tm - tm[0]) / dt).astype(np.int64)
            ch = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
            s_m, e_m = ch.astype(np.int64), np.r_[ch[1:], n_m].astype(np.int64)
            d_m, used = np.full(ch.size, dt), "calendar"
        elif clk == "calendar" or float(cw[-1]) <= 1e-18:
            k = min(max(1, bt), n_m)
            ed = np.ceil(np.arange(1, k) * (n_m / float(k))).astype(np.int64)
            e_m = np.unique(np.clip(ed, 1, n_m))
        else:
            dv = float(thr) if thr else max(float(cw[-1]) / float(max(bt, 1)), 1e-12)
            if float(cw[-1]) / dv > float(n_m):
                e_m = np.r_[np.flatnonzero(np.r_[True, w[1:] > 0.0])[1:], n_m].astype(np.int64)
            else:
                tg = np.arange(1, int(math.floor(float(cw[-1]) / dv)) + 1, dtype=np.float64) * dv
                idx = np.searchsorted(cw, tg, side="left")
                e_m = idx[idx < n_m].astype(np.int64) + 1
        if not d_m.size:
            e_m = np.append(e_m, n_m) if (e_m.size == 0 or int(e_m[-1]) < n_m) else e_m
            s_m = np.r_[0, e_m[:-1]].astype(np.int64)
            if clk != "calendar":
                s_m, e_m = s_m[(kp := e_m > s_m)], e_m[kp]
            d_m = np.full(s_m.size, math.nan)
            if clk != "calendar" and has_t:
                te = tm[e_m - 1]
                d_m = np.maximum(te - np.r_[tm[0], te[:-1]], 0.0)
        modes.add(used)
        hi, lo = np.maximum.reduceat(pm, s_m), np.minimum.reduceat(pm, s_m)
        cols.append((pm[s_m], hi, lo, pm[e_m - 1], d_m, np.full(s_m.size, sid, dtype=np.int64)))
    if not cols:
        emp = {k: np.empty(0, dtype=np.int64 if k == "seg_id" else float) for k in _BK}
        return emp, ("tick" if clk == "calendar" else clk)
    out = {k: np.concatenate([r[i] for r in cols]) for i, k in enumerate(_BK)}
    return out, ("calendar" if "calendar" in modes else "tick")


def _clock_stats(bars):
    cl, dur, rid = bars["close"], bars["duration"], bars["seg_id"]
    nb = int(cl.size)
    idx = np.flatnonzero(rid[1:] == rid[:-1]) + 1 if nb >= 2 else np.empty(0, np.int64)
    if idx.size < 2:
        return {**_C0, "n_bars": nb}
    r, br = np.log(cl[idx] / cl[idx - 1]), rid[idx]
    m, rc = int(r.size), r - float(np.mean(r))
    ss = _dot(rc, rc)
    m2, vu = ss / float(m), ss / float(m - 1)
    skew = (_dot(rc * rc, rc) / float(m)) / (m2**1.5) if m2 > 1e-30 else math.nan
    kurt = (_dot(rc * rc, rc * rc) / float(m)) / (m2 * m2) - 3.0 if m2 > 1e-30 else math.nan
    r_st = np.flatnonzero(np.r_[True, br[1:] != br[:-1]])
    r_en = np.r_[r_st[1:], m]
    rr = np.repeat(np.arange(r_st.size), r_en - r_st)
    p1 = np.flatnonzero(rr[1:] == rr[:-1])
    acf_1 = _dot(rc[p1], rc[p1 + 1]) / (float(p1.size) * m2) if p1.size and m2 > 1e-30 else math.nan
    vr = {}
    for q in (2, 4):
        num, den = 0.0, 0.0
        for a, b in zip(r_st, r_en):
            if (tm := int(b - a)) > q:
                cs = np.r_[0.0, np.cumsum(rc[a:b])]
                w = cs[q:] - cs[:-q]
                num, den = num + _dot(w, w), den + float(q * (tm - q + 1)) * (1.0 - float(q) / float(tm))
        vr[q] = (num / den) / vu if (den > 1e-30 and vu > 1e-30) else math.nan
    fd = dur[np.isfinite(dur) & (dur >= 0.0)]
    dcv = float(np.std(fd) / np.mean(fd)) if (fd.size >= 2 and float(np.mean(fd)) > 1e-15) else math.nan
    return dict(zip(_CK, (nb, m, math.sqrt(vu) if vu > 0.0 else 0.0, skew, kurt, acf_1, vr[2], vr[4], dcv)))


def event_clock_microstructure(
    prices,
    volumes,
    timestamps=None,
    *,
    calendar_interval_sec=60.0,
    vol_threshold=None,
    dollar_threshold=None,
    market_ids=None,
):
    """Calendar vs. volume/dollar event clocks on log bar returns (moments, VR, duration CV)."""
    pr, vr = np.ascontiguousarray(prices, dtype=np.float64), np.ascontiguousarray(volumes, dtype=np.float64)
    bad = pr.ndim != 1 or vr.ndim != 1 or pr.size != vr.size or calendar_interval_sec <= 0.0
    bad = bad or (vol_threshold is not None and vol_threshold <= 0.0)
    if bad or (dollar_threshold is not None and dollar_threshold <= 0.0):
        raise ValueError("Invalid prices, volumes, calendar_interval_sec, or thresholds")
    ta = _to_sec(timestamps, pr.size)
    ok = np.isfinite(pr) & (pr > 0.0) & np.isfinite(vr) & (vr >= 0.0)
    ok = ok & np.isfinite(ta) if ta is not None else ok
    if int(np.count_nonzero(ok)) < 2:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in _E0.items()}
    pf, tf, st, en, vf = _prep(pr, ok, None if market_ids is None else np.asarray(market_ids), ta, vr)
    res, mode = {}, "tick"
    for clk, thr in (("calendar", None), ("volume", vol_threshold), ("dollar", dollar_threshold)):
        bars, u = _build_bars(pf, vf, tf, st, en, clk, calendar_interval_sec, thr)
        res[clk], mode = _clock_stats(bars), (u if clk == "calendar" else mode)
    kc, kv, kd = (_cf(res[c]["excess_kurtosis"]) for c in ("calendar", "volume", "dollar"))
    vc, vv = _cf(res["calendar"]["return_vol"]), _cf(res["volume"]["return_vol"])
    krv, krd = (math.nan if None in (kc, kv) else kc - kv), (math.nan if None in (kc, kd) else kc - kd)
    rat = (vv / vc) if (vc is not None and vv is not None and vc > 1e-15) else math.nan
    return dict(zip(_ECK, (res["calendar"], res["volume"], res["dollar"], mode, krv, krd, rat)))


def range_volatility_and_chl_spread(prices, timestamps=None, *, bar_sec=None, n_bars=None, market_ids=None):
    """Panel-isolated OHLC range volatility (CC, Parkinson, GK, RS) and Abdi-Ranaldo CHL spread."""
    pr = np.ascontiguousarray(prices, dtype=np.float64)
    if pr.ndim != 1 or (bar_sec is not None and bar_sec <= 0.0) or (n_bars is not None and n_bars < 2):
        raise ValueError("Invalid prices, bar_sec, or n_bars")
    ta = _to_sec(timestamps, pr.size)
    ok = (np.isfinite(pr) & (pr > 0.0)) & (True if ta is None else np.isfinite(ta))
    if int(np.count_nonzero(ok)) < 2:
        return {"n_bars": 0, "n_pairs": 0, **dict.fromkeys(_RK, math.nan)}
    pf, tf, st, en = _prep(pr, ok, None if market_ids is None else np.asarray(market_ids), ta)
    bt = tf if bar_sec is not None else None
    dt_b = bar_sec or 60.0
    bars, _ = _build_bars(pf, np.ones(pf.size), bt, st, en, "calendar", dt_b, None, n_bars)
    op, hi, lo, cl = (np.log(bars[k]) for k in ("open", "high", "low", "close"))
    rid, nb = bars["seg_id"], int(cl.size)
    if nb < 2:
        return {"n_bars": nb, "n_pairs": 0, **dict.fromkeys(_RK, math.nan)}
    hl, co, same = hi - lo, cl - op, rid[1:] == rid[:-1]
    vp, vgk = _dot(hl, hl) / (4.0 * _LN2 * float(nb)), float(np.mean(0.5 * hl * hl - _GK_C * co * co))
    vrs, np_ = float(np.mean((hi - cl) * (hi - op) + (lo - cl) * (lo - op))), int(np.count_nonzero(same))
    vcc, chl_v, chl_l = math.nan, math.nan, math.nan
    if np_ > 0:
        dc, eta = cl[1:][same] - cl[:-1][same], 0.5 * (hi + lo)
        vcc, c0, e0, e1 = _dot(dc, dc) / float(np_), cl[:-1][same], eta[:-1][same], eta[1:][same]
        chl_l = math.sqrt(chl_v := 4.0 * max(0.0, _dot(c0 - e0, c0 - e1) / float(np_)))
    chl_p = chl_l * float(np.mean(bars["close"])) if math.isfinite(chl_l) else math.nan
    trid = np.repeat(np.arange(st.size, dtype=np.int64), en - st)
    pos_dp = np.abs(np.diff(pf))[trid[1:] == trid[:-1]]
    tk = float(np.min(pos_dp[pos_dp > 1e-12])) if bool(np.any(pos_dp > 1e-12)) else math.nan
    et = chl_p / tk if (_cf(chl_p) is not None and _cf(tk) is not None) else math.nan
    rr = math.sqrt(vrs / vcc) if (_cf(vcc) is not None and vcc > 1e-30 and vrs >= 0.0) else math.nan
    cv = math.sqrt(vcc) if _cf(vcc) is not None else math.nan
    p_v, g_v, r_v = math.sqrt(max(vp, 0.0)), math.sqrt(max(vgk, 0.0)), math.sqrt(max(vrs, 0.0))
    vals = (vcc, cv, vp, p_v, vgk, g_v, vrs, r_v, rr, chl_v, chl_l, chl_p, tk, et)
    return {"n_bars": nb, "n_pairs": np_, **dict(zip(_RK, vals))}


def binary_entropy_boundary_regimes(prices, volumes=None, signs=None, *, market_ids=None):
    """Binary Shannon entropy (nats) and probability boundary regimes with panel isolation."""
    pr, n = np.ascontiguousarray(prices, dtype=np.float64), np.asarray(prices).size
    vr = np.ones(n, dtype=np.float64) if volumes is None else np.ascontiguousarray(volumes, dtype=np.float64)
    sr = None if signs is None else np.ascontiguousarray(signs, dtype=np.float64)
    mkr = None if market_ids is None else np.asarray(market_ids)
    if pr.ndim != 1 or any(a is not None and (a.ndim != 1 or a.size != n) for a in (vr, sr, mkr)):
        raise ValueError("Input arrays must be 1D with identical length")
    ok = np.isfinite(pr) & (pr > 0.0) & (pr < 1.0) & np.isfinite(vr) & (vr >= 0.0)
    ok = ok & np.isfinite(sr) if sr is not None else ok
    r0 = {r: dict(zip(_RGK, (0, 0.0, 0.0, math.nan, math.nan, math.nan, math.nan))) for r in _REG}
    emp = {**dict.fromkeys(_BKEYS, math.nan), "n_obs": 0, "regimes": r0}
    if int(np.count_nonzero(ok)) < 2:
        return emp
    pf, _, st, en, vf, sf = _prep(pr, ok, mkr, None, vr, sr)
    trid = np.repeat(np.arange(st.size, dtype=np.int64), en - st)
    idx = np.flatnonzero(trid[1:] == trid[:-1]) + 1
    if idx.size == 0:
        return emp
    pv, adp, vv = pf[idx], np.abs(pf[idx] - pf[idx - 1]), vf[idx]
    q = np.minimum(pv, 1.0 - pv)
    ent, reg = (-q * np.log(q) - (1.0 - q) * np.log1p(-q)), np.searchsorted(np.array([0.05, 0.15]), q, side="right")
    cnt, vs = np.bincount(reg, minlength=3), np.bincount(reg, weights=vv, minlength=3)
    adps, ents = np.bincount(reg, weights=adp, minlength=3), np.bincount(reg, weights=ent, minlength=3)
    bs = np.bincount(reg, weights=np.where(sf[idx] > 0.0, vv, 0.0), minlength=3) if sf is not None else None
    tn, tv, me, md = float(idx.size), float(np.sum(vv)), float(np.mean(ent)), float(np.mean(adp))
    hc, dc = ent - me, adp - md
    shh, sdd, shd = _dot(hc, hc), _dot(dc, dc), _dot(hc, dc)
    ok_r = shh > 1e-30 and sdd > 1e-30
    corr = shd / math.sqrt(shh * sdd) if ok_r else math.nan
    sl = shd / shh if ok_r else (0.0 if shh > 1e-30 else math.nan)
    r2 = min(max((shd * shd) / (shh * sdd), 0.0), 1.0) if ok_r else (0.0 if shh > 1e-30 else math.nan)
    regs = {}
    for k, nm in enumerate(_REG):
        ck, vk = int(cnt[k]), float(vs[k])
        bvs = float(bs[k] / vk) if (bs is not None and vk > 0.0) else math.nan
        vs_s = vk / tv if tv > 0.0 else math.nan
        adp_m, ent_m = (float(a[k] / ck) if ck else math.nan for a in (adps, ents))
        regs[nm] = dict(zip(_RGK, (ck, ck / tn, vs_s, adp_m, vk / ck if ck else math.nan, bvs, ent_m)))
    ex_dp, mid_dp = regs["near_resolution"]["mean_abs_dp"], regs["mid_range"]["mean_abs_dp"]
    bvr = ex_dp / mid_dp if (_cf(ex_dp) is not None and _cf(mid_dp) is not None and mid_dp > 1e-15) else math.nan
    return dict(zip(_BKEYS, (int(idx.size), me, md, corr, sl, r2, bvr))) | {"regimes": regs}


class EventClockAndBoundaryMicrostructureAnalysis(Analysis):
    """Cross-platform event-clock, range volatility & CHL spread, and boundary regime analysis."""

    def __init__(
        self,
        kalshi_trades_dir: _Dir = None,
        polymarket_trades_dir: _Dir = None,
        polymarket_markets_dir: _Dir = None,
        polymarket_blocks_dir: _Dir = None,
        calendar_interval_sec: float = 60.0,
        range_bar_sec: float | None = 60.0,
        vol_threshold: float | None = None,
        dollar_threshold: float | None = None,
    ):
        super().__init__("event_clock_and_boundary_microstructure", "Cross-platform event-clock and boundary")
        self.kalshi_trades_dir = Path(kalshi_trades_dir or _BASE / "data/kalshi/trades")
        self.polymarket_trades_dir = Path(polymarket_trades_dir or _BASE / "data/polymarket/trades")
        self.polymarket_markets_dir = Path(polymarket_markets_dir or _BASE / "data/polymarket/markets")
        self.polymarket_blocks_dir = Path(polymarket_blocks_dir or _BASE / "data/polymarket/blocks")
        self.calendar_interval_sec = float(calendar_interval_sec)
        self.range_bar_sec = None if range_bar_sec is None else float(range_bar_sec)
        self.vol_threshold = None if vol_threshold is None else float(vol_threshold)
        self.dollar_threshold = None if dollar_threshold is None else float(dollar_threshold)

    def _has_pq(self, attr: str) -> bool:
        return (d := getattr(self, attr)).exists() and any(d.glob("*.parquet"))

    def _load_kalshi(self, con):
        if not self._has_pq("kalshi_trades_dir"):
            return pd.DataFrame(columns=_EMPTY)
        q = "SELECT ticker market_id, EPOCH(CAST(created_time AS TIMESTAMPTZ)) ts, CAST(yes_price AS DOUBLE)/100.0 prob, IF(LOWER(TRIM(CAST(taker_side AS VARCHAR)))='yes',1.0,-1.0) sign, GREATEST(COALESCE(CAST(count AS DOUBLE),0.0),0.0) vol FROM read_parquet(?) WHERE CAST(yes_price AS DOUBLE) BETWEEN 1 AND 99 ORDER BY 1, 2"
        return con.execute(q, [str(self.kalshi_trades_dir / "*.parquet")]).df()

    def _load_polymarket(self, con):
        if not (self._has_pq("polymarket_markets_dir") and self._has_pq("polymarket_trades_dir")):
            return pd.DataFrame(columns=_EMPTY)
        t_rows, mp = [], str(self.polymarket_markets_dir / "*.parquet")
        for mid, cid in con.execute("SELECT id, clob_token_ids FROM read_parquet(?)", [mp]).fetchall():
            try:
                toks = json.loads(cid) if isinstance(cid, str) else cid
                if toks and len(toks) == 2:
                    t_rows += [(str(mid), str(toks[0]).strip(), True), (str(mid), str(toks[1]).strip(), False)]
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        if not t_rows:
            return pd.DataFrame(columns=_EMPTY)
        pt = pd.DataFrame(t_rows, columns=["market_id", "token_id", "is_t0"]).drop_duplicates("token_id")
        con.register("ptok", pt)
        tp = str(self.polymarket_trades_dir / "*.parquet")
        cols = {r[0].lower() for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [tp]).fetchall()}
        lc_e = "COALESCE(log_index, 0)" if "log_index" in cols else "0"
        ts_c = "timestamp," if "timestamp" in cols else ""
        ts_fb = "CAST(t.block_number AS DOUBLE)"
        ts_fb = f"COALESCE(EPOCH(CAST(t.timestamp AS TIMESTAMPTZ)), {ts_fb})" if ts_c else ts_fb
        j_sql, ts_e = "", ts_fb
        if self._has_pq("polymarket_blocks_dir"):
            bq = "CREATE TEMP TABLE pblk AS SELECT block_number, MIN(EPOCH(CAST(timestamp AS TIMESTAMPTZ))) ts FROM read_parquet(?) GROUP BY 1"
            con.execute(bq, [str(self.polymarket_blocks_dir / "*.parquet")])
            j_sql, ts_e = "LEFT JOIN pblk b ON t.block_number=b.block_number", f"COALESCE(b.ts, {ts_fb})"
        pq = f"WITH r AS (SELECT block_number, {lc_e} lc, {ts_c} TRIM(CAST(maker_asset_id AS VARCHAR)) ma, TRIM(CAST(taker_asset_id AS VARCHAR)) ta, CAST(maker_amount AS DOUBLE) m_amt, CAST(taker_amount AS DOUBLE) t_amt FROM read_parquet(?)) SELECT tr.market_id, {ts_e} ts, t.block_number, t.lc, tr.is_t0, (t.ma='0') m0, t.m_amt, t.t_amt FROM r t INNER JOIN ptok tr ON IF(t.ma='0',t.ta,t.ma)=tr.token_id {j_sql} WHERE (t.ma='0' OR t.ta='0') AND t.m_amt>0 AND t.t_amt>0 ORDER BY 1, 2 NULLS LAST, 3, 4"
        df = con.execute(pq, [tp]).df()
        m0, is0 = df["m0"].to_numpy(dtype=bool), df["is_t0"].to_numpy(dtype=bool)
        ma_v, ta_v = df["m_amt"].to_numpy(float), df["t_amt"].to_numpy(float)
        usdc, tok = np.where(m0, ma_v, ta_v), np.where(m0, ta_v, ma_v)
        rp = np.where(tok > 0.0, usdc / np.where(tok > 0.0, tok, 1.0), -1.0)
        df["prob"], df["sign"], df["vol"] = np.where(is0, rp, 1.0 - rp), np.where(m0 != is0, 1.0, -1.0), usdc / 1e6
        return df[(rp > 0.0) & (rp < 1.0)][_EMPTY].reset_index(drop=True)

    def run(self) -> AnalysisOutput:
        """Execute cross-platform event-clock, range/CHL spread, and boundary regime analysis."""
        with duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            with self.progress("Loading Kalshi trades"):
                k_df = self._load_kalshi(con)
            with self.progress("Loading Polymarket trades"):
                p_df = self._load_polymarket(con)
        res_map, rows = {}, []
        for plat, df in (("kalshi", k_df), ("polymarket", p_df)):
            mkts, ts = df["market_id"].to_numpy(), df["ts"].to_numpy(float)
            prob, sign, vol = df["prob"].to_numpy(float), df["sign"].to_numpy(float), df["vol"].to_numpy(float)
            kw = {"calendar_interval_sec": self.calendar_interval_sec, "market_ids": mkts}
            kw["vol_threshold"], kw["dollar_threshold"] = self.vol_threshold, self.dollar_threshold
            ec = event_clock_microstructure(prob, vol, ts, **kw)
            rv = range_volatility_and_chl_spread(prob, ts, bar_sec=self.range_bar_sec, market_ids=mkts)
            br = binary_entropy_boundary_regimes(prob, vol, sign, market_ids=mkts)
            res_map[plat] = {"event_clock": ec, "range_chl": rv, "boundary_regimes": br}
            head = [plat, len(df), ec["calendar_clock_mode"]]
            ks3 = ("n_bars", "excess_kurtosis", "return_vol")
            c1 = [d[k] for d in (ec["calendar"], ec["volume"], ec["dollar"]) for k in ks3]
            c2 = [ec["calendar"]["vr_2"], ec["volume"]["duration_cv"], ec["dollar"]["duration_cv"]]
            c3 = [ec[k] for k in _ECK[4:]] + [rv[k] for k in _RK[1:10]] + [br[k] for k in _BKEYS[1:]]
            c4 = [br["regimes"][r][k] for r in _REG for k in ("trade_share", "mean_abs_dp")]
            rows.append(tuple(head + c1 + c2 + c3 + c4))
        kb, pb = res_map["kalshi"]["boundary_regimes"], res_map["polymarket"]["boundary_regimes"]
        k1, p1 = ([_cf(x["regimes"][r]["mean_abs_dp"]) for r in _REG] for x in (kb, pb))
        c_rows = [{"regime": r, "kalshi_mean_abs_dp": a, "polymarket_mean_abs_dp": b} for r, a, b in zip(_RLBL, k1, p1)]
        cols = {"kalshi_mean_abs_dp": "#10B981", "polymarket_mean_abs_dp": "#3B82F6"}
        yk = ["kalshi_mean_abs_dp", "polymarket_mean_abs_dp"]
        tc, xl, yl = "Mean |dp| by Regime", "Regime", "Mean |dp|"
        chart = line_chart(c_rows, "regime", yk, title=tc, xLabel=xl, yLabel=yl, colors=cols)
        ke, pe = res_map["kalshi"]["event_clock"], res_map["polymarket"]["event_clock"]
        kv, pv = res_map["kalshi"]["range_chl"], res_map["polymarket"]["range_chl"]
        ps = (("kurtosis_reduction_vol", ke, pe), ("chl_spread_log", kv, pv), ("boundary_vol_ratio", kb, pb))
        sd = {f"{k}_diff": b[k] - a[k] if None not in (_cf(a[k]), _cf(b[k])) else math.nan for k, a, b in ps}
        res_map["summary_diff"] = sd
        fig = self._render_figure(res_map["kalshi"], res_map["polymarket"])
        return AnalysisOutput(figure=fig, data=pd.DataFrame(rows, columns=_OK), chart=chart, metadata=_san(res_map))

    def _render_figure(self, kr, pr) -> Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        lb = ["Cal.\nKurt.", "Vol.\nKurt.", "Dollar\nKurt.", "RS Vol\n(x100)", "CHL\n(x100)"]

        def _ev(r):
            e, v = r["event_clock"], r["range_chl"]
            rv_k = [_cf(v["rogers_satchell_vol"]), _cf(v["chl_spread_log"])]
            return [_cf(e[c]["excess_kurtosis"]) for c in ("calendar", "volume", "dollar")] + rv_k

        k_v, p_v, xp, bw = _ev(kr), _ev(pr), np.arange(len(lb), dtype=np.float64), 0.36
        ax1r = ax1.twinx()
        for off, vals, col, nm in ((-bw / 2, k_v, "#10B981", "Kalshi"), (bw / 2, p_v, "#3B82F6", "Polymarket")):
            ax1.bar(xp[:3] + off, [0.0 if v is None else v for v in vals[:3]], width=bw, color=col, label=nm)
            ax1r.bar(xp[3:] + off, [0.0 if v is None else v * 100.0 for v in vals[3:]], width=bw, color=col, alpha=0.75)
        ax1.axhline(0.0, color="#6B7280", ls=":", lw=1.0)
        if all(v is None for v in k_v + p_v):
            ax1.text(0.5, 0.5, "Insufficient observations", ha="center", va="center", transform=ax1.transAxes)
        ax1.set(xticks=xp, xticklabels=lb, ylabel="Excess Kurtosis", title="Event-Clock Kurtosis, RS Vol & CHL")
        ax1r.set_ylabel("Log Vol / CHL Spread (x100)")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, axis="y", alpha=0.3)
        kb, pb, xr = kr["boundary_regimes"]["regimes"], pr["boundary_regimes"]["regimes"], np.arange(3, dtype=float)
        ax2r = ax2.twinx()
        s2 = [(-bw / 2, kb, "#10B981", "#047857", "o--", "Kalshi")]
        s2.append((bw / 2, pb, "#3B82F6", "#1D4ED8", "s--", "Polymarket"))
        for off, rd, col, dcol, mk, nm in s2:
            dp = [0.0 if _cf(rd[r]["mean_abs_dp"]) is None else float(rd[r]["mean_abs_dp"]) for r in _REG]
            en = [0.0 if _cf(rd[r]["mean_entropy"]) is None else float(rd[r]["mean_entropy"]) for r in _REG]
            ax2.bar(xr + off, dp, width=bw, color=col, label=f"{nm} Mean |dp|")
            ax2r.plot(xr + off, en, mk, color=dcol, lw=1.6, label=f"{nm} Entropy")
        ax2.set(xticks=xr, xticklabels=_RLBL, ylabel="Mean |dp|", title="Boundary Regimes: Mean |dp| & Entropy")
        ax2r.set_ylabel("Binary Shannon Entropy (nats)")
        ax2.grid(True, axis="y", alpha=0.3)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
        fig.tight_layout()
        return fig
